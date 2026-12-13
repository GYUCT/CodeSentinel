"""三个真实本地只读原子工具；不开放任意 Shell，不对大结果做压缩或冷热归档。"""

import asyncio
from collections.abc import Callable, Iterator
import inspect
from pathlib import Path
import re
import subprocess
from typing import Any

from codesentinel.harness.hooks import ToolHandler
from codesentinel.harness.security import validate_workspace_path


def _checked_path(workspace: Path, path: str) -> Path:
    """直接调用工具时也强制路径边界，不能只依赖调用方是否挂载 Hook。"""
    reason = validate_workspace_path(path, workspace)
    if reason:
        raise PermissionError(reason)
    return (workspace / path).resolve()


def _positive_int(value: int, name: str) -> None:
    """避免布尔值和负下标绕过按行读取范围约束。"""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} 必须为正整数")


def _files_under(path: Path, workspace: Path) -> Iterator[Path]:
    """逐目录解析真实路径，跳过凭据/生成目录与越界链接，避免链接环。"""
    stack = [path]
    visited: set[Path] = set()
    while stack:
        current = stack.pop()
        try:
            if validate_workspace_path(str(current), workspace):
                continue
            resolved = current.resolve()
            if resolved in visited:
                continue
            visited.add(resolved)
            if resolved.is_file():
                yield resolved
            elif resolved.is_dir():
                stack.extend(
                    entry for entry in reversed(sorted(resolved.iterdir()))
                    if entry.name not in {".git", ".venv", "__pycache__", ".runtime_data", ".pytest_cache"}
                )
        except (OSError, RuntimeError):
            raise


def build_mvp_tool_bundle(workspace_root: Path) -> tuple[list[dict[str, Any]], dict[str, ToolHandler]]:
    """绑定工作区并返回 OpenAI schema 与异步 handler；所有实际操作都在调用时执行。"""
    workspace = workspace_root.resolve()

    def read_workspace_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        """读取真实 UTF-8 文本并附精确行号；不存在文件明确抛错供熔断统计。"""
        candidate = _checked_path(workspace, path)
        _positive_int(start_line, "start_line")
        _positive_int(end_line, "end_line")
        if end_line < start_line:
            raise ValueError("end_line 不能小于 start_line")
        lines: list[str] = []
        with candidate.open("r", encoding="utf-8", errors="replace") as handle:
            for index, line in enumerate(handle, 1):
                if index > end_line:
                    break
                if index >= start_line:
                    lines.append(f"{candidate.relative_to(workspace).as_posix()}:{index}: {line.rstrip()}")
        return "\n".join(lines) or f"{path}: 指定范围内无内容"

    def read_git_diff(target: str = "HEAD~1..HEAD", path: str | None = None) -> str:
        """以参数数组执行真实 git diff；拒绝目标选项注入，禁止外部 diff/textconv。"""
        if not isinstance(target, str) or not target.strip() or target.startswith("-") or "\x00" in target:
            raise ValueError("target 必须为不以 - 开头的 Git 修订范围")
        command = [
            "git", "-c", "core.fsmonitor=false", "--no-pager", "--literal-pathspecs",
            "diff", "--no-ext-diff", "--no-textconv", "--relative", "--no-renames",
        ]
        scope = "."
        if path is not None:
            candidate = _checked_path(workspace, path)
            scope = candidate.relative_to(workspace).as_posix()
        # 两次查询使用相同子树范围；关闭重命名合并，旧敏感路径也必须单独受检。
        names = subprocess.run(
            [*command, "--name-only", "-z", target, "--", scope],
            shell=False, cwd=workspace, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10,
        )
        if names.returncode != 0:
            raise RuntimeError(f"git diff 路径预检失败 ({names.returncode}): {names.stderr.strip()}")
        for changed_path in names.stdout.split("\x00"):
            if changed_path:
                reason = validate_workspace_path(changed_path, workspace)
                if reason:
                    raise PermissionError(f"git diff 路径预检拒绝: {reason}")
        result = subprocess.run(
            [*command, target, "--", scope], shell=False, cwd=workspace, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(f"git diff 失败 ({result.returncode}): {result.stderr.strip()}")
        return result.stdout or "指定范围没有 Git 差异。"

    def grep_logs(path: str, pattern: str, max_matches: int = 50) -> str:
        """真实逐行正则检索并返回 file:line；匹配行不截短，刻意暴露原始日志膨胀。"""
        candidate = _checked_path(workspace, path)
        _positive_int(max_matches, "max_matches")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("pattern 必须为非空字符串")
        if not candidate.exists():
            raise FileNotFoundError(path)
        regex = re.compile(pattern)
        matches: list[str] = []
        for file in _files_under(candidate, workspace):
            with file.open("r", encoding="utf-8", errors="replace") as handle:
                for index, line in enumerate(handle, 1):
                    if regex.search(line):
                        matches.append(f"{file.relative_to(workspace).as_posix()}:{index}: {line.rstrip()}")
                        if len(matches) >= max_matches:
                            return "\n".join(matches)
        return "\n".join(matches) or "未找到匹配日志；不能据此推断不存在故障。"

    def adapt(function: Callable[..., str]) -> ToolHandler:
        """类型校验与真实调用均 await 完成；不产生后台队列或未等待的任务。"""
        signature = inspect.signature(function)

        async def handler(args: dict[str, Any]) -> str:
            """先校验命名参数，再将阻塞文件/Git 操作放在线程中等待执行完成。"""
            signature.bind(**args)
            return await asyncio.to_thread(function, **args)
        return handler

    definitions = [
        ("read_workspace_file", "按行读取工作区文本并返回精确路径/行号。",
         {"path": {"type": "string"}, "start_line": {"type": "integer", "minimum": 1, "default": 1},
          "end_line": {"type": "integer", "minimum": 1, "default": 200}}, ["path"], read_workspace_file),
        ("read_git_diff", "读取真实 Git 修订范围差异，不执行外部 diff。",
         {"target": {"type": "string", "default": "HEAD~1..HEAD"}, "path": {"type": "string"}}, [], read_git_diff),
        ("grep_logs", "逐行检索工作区日志，返回真实路径与行号。",
         {"path": {"type": "string"}, "pattern": {"type": "string"},
          "max_matches": {"type": "integer", "minimum": 1, "default": 50}}, ["path", "pattern"], grep_logs),
    ]
    schemas = [
        {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False},
        }}
        for name, description, properties, required, _ in definitions
    ]
    return schemas, {name: adapt(function) for name, _, _, _, function in definitions}
