"""结构化 Markdown 切块和 PG simple 配置可用的中英混合词素。"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml


@dataclass(frozen=True)
class KnowledgeChunk:
    """与 M0 knowledge_chunks 字段一致的知识块，元数据保留来源和原文行号。"""

    doc_id: str
    component_tag: str
    error_signature: str
    title: str
    content: str
    metadata: dict[str, Any]


def build_searchable_lexemes(text: str, *, error_signature: str = "", title: str = "") -> str:
    """保留原始错误码、拆分英文标识符并生成中文二元词；输出顺序稳定且去重。"""
    terms: dict[str, None] = {}
    for token in re.findall(r"[A-Za-z0-9]+(?:[-_.:/][A-Za-z0-9]+)*|[\u4e00-\u9fff]+", f"{error_signature} {title} {text}"):
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            for index in range(max(1, len(token) - 1)):
                terms[token[index:index + 2]] = None
        else:
            terms[token] = None
            terms[token.casefold()] = None
            for part in re.split(r"[-_.:/]", token.casefold()):
                if part:
                    terms[part] = None
    return " ".join(terms)


def chunk_markdown_document(
    raw_text: str, *, source_path: str = "", max_chars: int = 900, overlap_chars: int = 120,
) -> list[KnowledgeChunk]:
    """优先按二三级标题切块；普通文本滑窗重叠，围栏代码作为不可分割原子块。"""
    if type(max_chars) is not int or type(overlap_chars) is not int or not 0 <= overlap_chars < max_chars:
        raise ValueError("要求 max_chars > overlap_chars >= 0 且均为整数")
    lines = raw_text.lstrip("\ufeff").splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError("知识文档必须包含顶部 YAML Frontmatter")
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        raise ValueError("Frontmatter 未闭合")
    meta = yaml.safe_load("".join(lines[1:end]))
    required = ("doc_id", "component_tag", "error_signature", "title")
    if not isinstance(meta, dict) or any(not isinstance(meta.get(key), str) or not meta[key].strip() for key in required):
        raise ValueError("知识文档缺少非空字符串元数据")
    if len(meta["doc_id"]) > 64 or len(meta["component_tag"]) > 64 or len(meta["error_signature"]) > 128:
        raise ValueError("知识元数据超过 M0 表字段长度")
    chunks: list[KnowledgeChunk] = []
    plain: list[str] = []
    plain_start = end + 2
    heading = ""

    def emit(text: str, start_line: int, *, fenced: bool = False) -> None:
        """逐块保存原文位置；超长围栏允许超过字符软上限并显式标记。"""
        if not text.strip():
            return
        chunks.append(KnowledgeChunk(
            *(meta[key].strip() for key in required), content=text,
            metadata={"source_path": source_path, "start_line": start_line,
                      "end_line": start_line + text.rstrip("\n").count("\n"), "heading": heading,
                      "chunk_index": len(chunks), "oversize_fence": fenced and len(text) > max_chars},
        ))

    def flush() -> None:
        """按行/段落边界滑窗，极端单行才按字符切分；保证所有原文均被覆盖。"""
        text = "".join(plain)
        start = 0
        while start < len(text):
            stop = min(start + max_chars, len(text))
            if stop < len(text):
                boundary = text.rfind("\n", start + max_chars // 2, stop)
                if boundary >= 0:
                    stop = boundary + 1
            emit(text[start:stop], plain_start + text[:start].count("\n"))
            if stop == len(text):
                break
            start = max(start + 1, stop - overlap_chars)
        plain.clear()

    index = end + 1
    while index < len(lines):
        line = lines[index]
        fence = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if fence:
            flush()
            marker = fence[1]
            fence_end = index + 1
            while fence_end < len(lines) and not re.match(rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}\s*$", lines[fence_end]):
                fence_end += 1
            if fence_end == len(lines):
                raise ValueError("Markdown 围栏代码块未闭合")
            emit("".join(lines[index:fence_end + 1]), index + 1, fenced=True)
            index = fence_end + 1
            plain_start = index + 1
            continue
        if re.match(r"^#{2,3}\s+", line):
            flush()
            heading = line.strip().lstrip("# ")
            plain_start = index + 1
        if not plain:
            plain_start = index + 1
        plain.append(line)
        index += 1
    flush()
    return chunks


def load_knowledge_directory(kb_dir: Path) -> list[KnowledgeChunk]:
    """稳定扫描全部 Markdown，拒绝越界链接及跨文件重复 doc_id，不静默跳过坏文档。"""
    root = kb_dir.resolve(strict=True)
    result: list[KnowledgeChunk] = []
    doc_ids: set[str] = set()
    for file in sorted(root.rglob("*.md")):
        if not file.resolve().is_relative_to(root):
            raise ValueError("知识文档链接越出目录")
        chunks = chunk_markdown_document(file.read_text(encoding="utf-8"), source_path=file.relative_to(root).as_posix())
        if not chunks:
            raise ValueError(f"知识文档没有正文: {file.name}")
        if chunks[0].doc_id in doc_ids:
            raise ValueError("多个知识文件使用同一 doc_id")
        doc_ids.add(chunks[0].doc_id)
        result.extend(chunks)
    return result
