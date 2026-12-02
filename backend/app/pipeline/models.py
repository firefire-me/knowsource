"""RAG 链路共享的数据结构。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Section:
    """Markdown 解析出的叶子小节（通常对应一个三级标题）。"""

    heading_path: tuple[str, ...]   # 如 ("差旅报销制度", "第二章 交通费用", "2.3 夜间加班打车")
    text: str                       # 该小节正文（不含标题行）


@dataclass(frozen=True)
class Document:
    doc_id: str                     # 取文件名（不含扩展名）
    title: str
    acl_tags: tuple[str, ...]       # ACL 预留字段，本版不参与过滤
    sections: tuple[Section, ...]


@dataclass(frozen=True)
class Chunk:
    """两级切分产物。child 用于检索，parent 用于喂生成上下文。"""

    chunk_id: str                   # 人类可读确定性 ID：{doc_id}::p{n}::c{m}
    doc_id: str
    parent_id: str                  # child 指向所属 parent；parent 自身该字段等于 chunk_id
    order: int                      # 在文档内的顺序号
    heading_path: str               # " > " 拼接的完整标题路径
    text: str
    token_count: int
    is_parent: bool

    @property
    def doc_title(self) -> str:
        return self.heading_path.split(" > ")[0] if self.heading_path else self.doc_id


@dataclass(frozen=True)
class ScoredChunk:
    """单路召回的一条结果。route 标识来源路线，便于前端分路可视化。"""

    chunk_id: str
    score: float
    route: str
