"""两级切分器（Parent-Document Retrieval）。

- parent：按标题小节聚合，超长小节再滑窗，上下文完整，喂给生成
- child：对 parent 按固定窗口 + overlap 切分，语义聚焦，用于检索
- 每个 chunk 携带完整 heading_path，脱离原文仍保留语义归属
"""
from __future__ import annotations

from ..settings import ChunkConfig
from .models import Chunk, Document, Section
from .tokenizer import tokenize


def _sliding_windows(text: str, size: int, overlap: int) -> list[str]:
    """按字符数滑窗切分，步长 = size - overlap。"""
    if len(text) <= size:
        return [text]
    step = size - overlap
    windows: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            windows.append(piece)
        if start + size >= len(text):
            break
        start += step
    return windows


def _make_chunk(
    doc_id: str,
    parent_index: int,
    child_index: int | None,
    order: int,
    heading_path: str,
    text: str,
    is_parent: bool,
    parent_id: str,
) -> Chunk:
    pid = f"{doc_id}::p{parent_index}"
    chunk_id = pid if is_parent else f"{pid}::c{child_index}"
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        parent_id=pid if not is_parent else parent_id,
        order=order,
        heading_path=heading_path,
        text=text,
        token_count=len(tokenize(text)),
        is_parent=is_parent,
    )


def build_chunks(documents: list[Document], config: ChunkConfig) -> list[Chunk]:
    """把多个 Document 切成 parent + child 的扁平 chunk 列表，按文档与顺序排列。"""
    chunks: list[Chunk] = []
    order = 0
    parent_index = 0

    for doc in documents:
        section: Section
        for section in doc.sections:
            heading_path = " > ".join(section.heading_path)
            for parent_text in _sliding_windows(section.text, config.parent_max, overlap=0):
                pid = f"{doc.doc_id}::p{parent_index}"
                parent = _make_chunk(
                    doc.doc_id, parent_index, None, order,
                    heading_path, parent_text, True, pid,
                )
                chunks.append(parent)
                order += 1

                child_texts = _sliding_windows(
                    parent_text, config.child_size, config.child_overlap
                )
                for child_index, child_text in enumerate(child_texts):
                    child = _make_chunk(
                        doc.doc_id, parent_index, child_index, order,
                        heading_path, child_text, False, pid,
                    )
                    chunks.append(child)
                    order += 1
                parent_index += 1

    return chunks


def split_by_level(chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """拆分 parent / child 两个有序列表。"""
    parents = [c for c in chunks if c.is_parent]
    children = [c for c in chunks if not c.is_parent]
    return parents, children
