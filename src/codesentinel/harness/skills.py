"""二阶段技能读取：扫描只保留元数据，按已注册名称加载完整 SOP。"""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any

import yaml

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillMeta:
    """不可变技能索引条目；只保存名称、简介、标签与白名单文件路径。"""

    name: str
    description: str
    tags: tuple[str, ...]
    file_path: Path


class SkillLoader:
    """启动时只读取 Frontmatter，不缓存正文；按需读取必须再次验证目录边界。"""

    def __init__(self, skills_dir: Path) -> None:
        """稳定扫描一层技能目录；非法 Frontmatter、重复名字或越界链接明确报错。"""
        self._root = skills_dir.resolve()
        self._index: dict[str, SkillMeta] = {}
        for path in sorted(self._root.glob("*/SKILL.md")):
            if not path.resolve().is_relative_to(self._root):
                raise ValueError("技能文件越出 skills_dir")
            metadata = self._read_frontmatter(path)
            name = metadata.get("name")
            description = metadata.get("description")
            tags = metadata.get("tags", [])
            if not isinstance(name, str) or re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) is None:
                raise ValueError(f"非法技能名称: {path.parent.name}")
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f"技能 {name} 缺少一句话 description")
            if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag.strip() for tag in tags):
                raise ValueError(f"技能 {name} 的 tags 必须是非空字符串列表")
            if name in self._index:
                raise ValueError(f"技能名称重复: {name}")
            self._index[name] = SkillMeta(
                name=name, description=" ".join(description.split()),
                tags=tuple(" ".join(tag.split()) for tag in tags), file_path=path,
            )
        _logger.info(json.dumps({
            "event": "skills.indexed", "count": len(self._index), "body_loaded": False,
        }))

    @staticmethod
    def _read_frontmatter(path: Path) -> dict[str, Any]:
        """逐行读取至第二个分隔符即停止，禁止扫描阶段 read_text 整份正文。"""
        with path.open("r", encoding="utf-8-sig") as handle:
            if handle.readline().strip() != "---":
                raise ValueError(f"技能 {path.parent.name} 缺少 YAML Frontmatter")
            lines: list[str] = []
            for line in handle:
                if line.strip() == "---":
                    break
                lines.append(line)
            else:
                raise ValueError(f"技能 {path.parent.name} 的 Frontmatter 未闭合")
        try:
            metadata = yaml.safe_load("".join(lines))
        except yaml.YAMLError as error:
            raise ValueError(f"技能 {path.parent.name} 的 YAML 非法") from error
        if not isinstance(metadata, dict):
            raise ValueError(f"技能 {path.parent.name} 的 Frontmatter 必须为映射")
        return metadata

    def list_skills(self) -> list[SkillMeta]:
        """按名称返回稳定排序的元数据副本，不读取或返回正文。"""
        return [self._index[name] for name in sorted(self._index)]

    def get_catalog_prompt(self) -> str:
        """仅渲染名称、一句话简介与标签，供 System Prompt 轻量注入。"""
        lines = [
            f"- {meta.name}: {meta.description} [tags: {', '.join(meta.tags)}]"
            for meta in self.list_skills()
        ]
        return "可按名称加载的技能：\n" + ("\n".join(lines) if lines else "（暂无技能）")

    def load_skill(self, name: str) -> str:
        """只查白名单索引；未知名称绝不拼成路径，合法名称才即时读取完整文件。"""
        meta = self._index.get(name)
        if meta is None:
            return f"[ERROR] 未注册技能: {name}；可用技能: {', '.join(sorted(self._index)) or '无'}"
        try:
            candidate = meta.file_path.resolve()
            if not candidate.is_relative_to(self._root):
                return "[ERROR] 技能文件已越出 skills_dir，拒绝读取"
            content = candidate.read_text(encoding="utf-8")
        except (OSError, RuntimeError, ValueError):
            return f"[ERROR] 无法安全读取技能: {name}"
        _logger.info(json.dumps({
            "event": "skills.loaded", "name": name, "chars": len(content),
        }))
        return content
