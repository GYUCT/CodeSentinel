"""确定性词法/路径守卫；只做校验，不执行命令、SQL 或文件正文读取。"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import shlex
from typing import Any

from codesentinel.harness.hooks import HookBus, HookFn

_FORBIDDEN_EXECUTABLES = frozenset({
    "rm", "rmdir", "del", "erase", "rd", "mkfs", "dd", "shutdown", "reboot",
    "halt", "poweroff", "kill", "killall", "pkill", "chmod", "chown", "sudo", "su",
    "mv", "cp", "tee", "curl", "wget", "nc", "ncat", "ssh", "scp", "python",
    "python3", "powershell", "pwsh", "cmd", "bash", "sh", "xargs",
})
_GIT_READONLY = frozenset({"status", "diff", "log", "show", "branch", "rev-parse", "blame", "grep"})
_SQL_FIRST_WORDS = frozenset({"SELECT", "EXPLAIN", "SHOW", "WITH", "DESCRIBE", "DESC"})
_SQL_FORBIDDEN = frozenset({
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "GRANT", "REVOKE",
    "COPY", "CREATE", "REPLACE", "MERGE", "CALL", "EXEC", "EXECUTE", "VACUUM",
    "LOCK", "SET", "INTO",
})


def _executable_name(token: str) -> str:
    """统一常见可执行路径和 Windows 扩展名，避免 /bin/rm 与 rm.exe 绕过。"""
    name = token.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return re.sub(r"\.(exe|com|cmd|bat)$", "", name)


def _validate_git(words: list[str]) -> str | None:
    """只允许明确的只读子命令；branch 的新建/删除及可写输出选项仍需单独拦截。"""
    args = words[1:]
    while args and args[0] in {"--no-pager", "--no-optional-locks", "--literal-pathspecs"}:
        args = args[1:]
    if not args or args[0] not in _GIT_READONLY:
        return "git 仅允许白名单内的只读子命令，且不接受配置/别名覆盖"
    subcommand, options = args[0], args[1:]
    dangerous_options = {
        "--output", "--ext-diff", "--textconv", "--exec", "--paginate",
        "--open-files-in-pager",
    }
    for option in options:
        flag = option.split("=", 1)[0]
        # Git 接受部分长选项缩写，--out=... 也可能写文件；不能仅比较完整名称。
        if option.startswith("-O") or (
            flag.startswith("--") and flag != "--"
            and any(dangerous.startswith(flag) for dangerous in dangerous_options)
        ):
            return "git 禁止写入输出文件、调用外部程序或打开外部 pager"
    if subcommand != "branch":
        return None
    list_mode = "--list" in options
    flags = {
        "-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "--show-current",
        "--list", "--no-color", "--color=never", "--no-abbrev", "--ignore-case",
    }
    value_flags = {"--contains", "--no-contains", "--merged", "--no-merged",
                   "--points-at", "--format", "--sort", "--abbrev"}
    index = 0
    while index < len(options):
        option = options[index]
        if option in flags:
            index += 1
        elif option.split("=", 1)[0] in value_flags:
            if "=" in option:
                index += 1
            elif index + 1 < len(options) and not options[index + 1].startswith("-"):
                index += 2
            else:
                return "git branch 查询参数缺少值"
        elif list_mode and not option.startswith("-"):
            index += 1
        else:
            return "git branch 仅允许查询，不允许创建、删除、重命名或修改上游"
    return None


def validate_shell_command(command: str) -> str | None:
    """保守校验 POSIX 风格命令；先拒绝替换/重定向，再逐复合段检查，不执行命令。

    shlex 不构成操作系统沙箱；不支持的引号/展开语法从严拒绝，不能用于证明任意命令无副作用。
    """
    if not isinstance(command, str) or not command.strip():
        return "Shell 命令必须为非空字符串"
    if any(marker in command for marker in (chr(96), "$", "<(", ">(", "\r", ">", "\x00", "^", "%", "!")):
        return "禁止命令替换、控制符、变量展开或重定向写入"
    try:
        shlex.split(command, posix=True)
        segments = [shlex.split(part, posix=True) for part in re.split(r"[;&|()\n]", command) if part.strip()]
    except ValueError:
        return "Shell 引号或转义未闭合，已从严阻断"
    for words in segments:
        if not words:
            continue
        for word in words:
            executable = _executable_name(word)
            if (
                executable in _FORBIDDEN_EXECUTABLES
                or executable.startswith("mkfs.")
                or re.fullmatch(r"python\d+(?:\.\d+)*", executable)
            ):
                return f"禁止高危命令或参数: {executable}"
        if _executable_name(words[0]) == "git":
            reason = _validate_git(words)
            if reason:
                return reason
    return None


def _mask_sql(sql: str) -> tuple[str, str | None]:
    """逐字符去注释/遮罩引号内容，保留语法边界；拒绝方言歧义与未闭合结构。"""
    output: list[str] = []
    index = 0
    while index < len(sql):
        char = sql[index]
        if sql.startswith("--", index):
            end = sql.find("\n", index + 2)
            index = len(sql) if end == -1 else end + 1
            output.append(" ")
        elif sql.startswith("/*", index):
            if sql[index:index + 3] == "/*!" or sql[index:index + 4].upper() == "/*M!":
                return "", "禁止 MySQL/MariaDB 可执行注释"
            end = sql.find("*/", index + 2)
            if end == -1:
                return "", "SQL 块注释未闭合"
            if "/*" in sql[index + 2:end]:
                return "", "禁止有方言歧义的嵌套块注释"
            index = end + 2
            output.append(" ")
        elif char in {"'", '"', chr(96)}:
            quote = char
            index += 1
            while index < len(sql):
                if sql[index] == "\\":
                    return "", "SQL 反斜杠转义存在方言歧义，请使用双写引号"
                if sql[index] == quote:
                    if index + 1 < len(sql) and sql[index + 1] == quote:
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            else:
                return "", "SQL 字符串或引用标识符未闭合"
            output.append(" ")
        elif char == "$" and re.match(r"\$(?:[A-Za-z_]\w*)?\$", sql[index:]):
            return "", "当前守卫不接受 dollar-quoted 方言字面量"
        elif sql.startswith("*/", index):
            return "", "SQL 出现未配对的块注释结束符"
        elif char == "#":
            return "", "当前守卫不接受有方言歧义的 # 注释/运算符"
        else:
            output.append(char)
            index += 1
    return "".join(output), None


def validate_readonly_sql(sql: str) -> str | None:
    """允许单条查询/计划；字符串内的注释符、分号和写关键字不参与判定。

    只支持双写引号转义；词法筛查不能替代数据库只读账户与只读事务，尤其不能证明函数无副作用。
    """
    if not isinstance(sql, str) or not sql.strip() or "\x00" in sql:
        return "SQL 必须为不含空字节的非空字符串"
    masked, reason = _mask_sql(sql)
    if reason:
        return reason
    statement = masked.rstrip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()
    if ";" in statement:
        return "禁止 SQL 多语句拼接"
    first = re.match(r"[A-Za-z_][A-Za-z_0-9$]*", statement.lstrip())
    if first is None or first.group().upper() not in _SQL_FIRST_WORDS:
        return "SQL 首关键字不在只读白名单内"
    words = re.findall(r"[A-Za-z_][A-Za-z_0-9$]*", statement.upper())
    for word in words:
        if word in _SQL_FORBIDDEN:
            return f"禁止 SQL 写操作、DDL 或锁关键字: {word}"
    for index, word in enumerate(words):
        if word == "FOR" and (
            words[index + 1:index + 2] == ["SHARE"]
            or words[index + 1:index + 3] == ["KEY", "SHARE"]
            or words[index + 1:index + 2] == ["UPDATE"]
            or words[index + 1:index + 4] == ["NO", "KEY", "UPDATE"]
        ):
            return "禁止 SQL FOR UPDATE / FOR SHARE 行锁"
    return None


_PRIVATE_DIRS: ContextVar[tuple[Path, ...]] = ContextVar("private_dirs", default=())


@contextmanager
def protect_runtime_dirs(directories: tuple[Path, ...]) -> Iterator[None]:
    """对当前图及下游只读工具屏蔽自定义归档目录，结束时恢复原边界。"""
    token = _PRIVATE_DIRS.set((*_PRIVATE_DIRS.get(), *directories))
    try:
        yield
    finally:
        _PRIVATE_DIRS.reset(token)


def validate_workspace_path(rel_path: str, workspace_root: Path) -> str | None:
    """真实 resolve 后校验包含关系与敏感文件名，阻断相对穿越、符号链接和凭据别名。"""
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        return "路径必须为不含空字节的非空字符串"
    try:
        root = workspace_root.resolve()
        path = Path(rel_path)
        # Windows ADS 的 name:stream 不能绕过 .env / .key 后缀判断。
        if any(":" in part for part in path.parts if part != path.anchor):
            return "禁止 Windows 备用数据流路径"
        candidate = (root / path).resolve()
        if not candidate.is_relative_to(root):
            return "路径越出工作区沙箱"
        private = {".runtime_data", ".task_outputs", ".transcripts", ".journals"}
        if any(part.rstrip(" .").casefold() in private for part in candidate.relative_to(root).parts):
            return "禁止从工作区工具读取运行时归档"
        if any(candidate.is_relative_to(directory) for directory in _PRIVATE_DIRS.get()):
            return "禁止从工作区工具读取会话证据目录"
        name = candidate.name.rstrip(" .").casefold()
        templates = {".env.example", ".env.sample", ".env.template"}
        if (
            (name == ".env" or name.startswith(".env.")) and name not in templates
        ) or Path(name).suffix in {".pem", ".key", ".p12"}:
            return "禁止读取敏感凭据文件"
    except (OSError, RuntimeError, ValueError):
        return "路径无法安全解析，已从严阻断"
    return None


def make_shell_security_hook(shell_tool_names: set[str] | None = None) -> HookFn:
    """按工具名或任一 command/cmd 参数触发检查；命名工具缺少命令时拒绝。"""
    names = frozenset(shell_tool_names if shell_tool_names is not None else {
        "shell", "bash", "run_shell", "execute_shell", "run_command",
    })

    def hook(
        tool_name: str, tool_args: dict[str, Any], tool_call_id: str,
        context: dict[str, Any] | None = None,
    ) -> str | None:
        """检查所有候选命令字段，不能以同时传 command/cmd 逃避检查。"""
        keys = [key for key in ("command", "cmd") if key in tool_args]
        if not keys:
            return "Shell 工具缺少 command/cmd" if tool_name in names else None
        for key in keys:
            reason = validate_shell_command(tool_args[key])
            if reason:
                return reason
        return None

    return hook


def make_readonly_sql_hook(sql_tool_names: set[str] | None = None) -> HookFn:
    """按工具名或任一 sql/query 字段触发 SQL 守卫，多个字段必须全部通过。"""
    names = frozenset(sql_tool_names if sql_tool_names is not None else {
        "sql", "query_sql", "execute_sql", "explain_sql", "postgres_query", "mysql_query",
    })

    def hook(
        tool_name: str, tool_args: dict[str, Any], tool_call_id: str,
        context: dict[str, Any] | None = None,
    ) -> str | None:
        """检查所有候选 SQL 字段；命名诊断工具没有查询时从严拒绝。"""
        keys = [key for key in ("sql", "query") if key in tool_args]
        if not keys:
            return "SQL 工具缺少 sql/query" if tool_name in names else None
        for key in keys:
            reason = validate_readonly_sql(tool_args[key])
            if reason:
                return reason
        return None

    return hook


def make_path_sandbox_hook(
    workspace_root: Path, path_arg_keys: tuple[str, ...] = ("path", "file_path", "rel_path")
) -> HookFn:
    """闭包固定沙箱根路径，并检查参数内所有约定的路径字段。"""
    root = workspace_root.resolve()

    def hook(
        tool_name: str, tool_args: dict[str, Any], tool_call_id: str,
        context: dict[str, Any] | None = None,
    ) -> str | None:
        """每个路径字段都要通过，不能靠安全 path 掩护越界 file_path。"""
        for key in path_arg_keys:
            if key in tool_args:
                reason = validate_workspace_path(tool_args[key], root)
                if reason:
                    return reason
        return None

    return hook


def build_default_security_hooks(workspace_root: Path) -> HookBus:
    """按 Shell、SQL、路径顺序装配前置安全钩子，供父子执行器复用同一策略。"""
    bus = HookBus()
    bus.register("PreToolUse", make_shell_security_hook(), name="shell_security")
    bus.register("PreToolUse", make_readonly_sql_hook(), name="readonly_sql")
    bus.register("PreToolUse", make_path_sandbox_hook(workspace_root), name="path_sandbox")
    return bus
