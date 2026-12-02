"""Ground truth 解析：把人类可读定位符落成真实 parent chunk 集合。

评测集不写死 chunk_id（切分参数一变 id 就变），而是用
`{doc, heading_contains}` 定位符，在运行时对照实际切分结果解析，
保证评测集与切分策略解耦。
"""
from __future__ import annotations

from ..pipeline.models import Chunk


def child_to_parent_id(child_chunk_id: str) -> str:
    """`员工手册::p3::c2` → `员工手册::p3`。

    parent 自身 id 不含 `::c`，原样返回，使该函数对 parent/child 都安全。
    """
    return child_chunk_id.rsplit("::c", 1)[0]


def ranked_parent_ids(reranked_child_ids: list[str]) -> list[str]:
    """把 rerank 后的 child 排名映射为去重保序的 parent 排名。

    同一 parent 的多个 child 只保留首次出现的位置，检索指标在小节级统计。
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for child_id in reranked_child_ids:
        parent_id = child_to_parent_id(child_id)
        if parent_id not in seen:
            seen.add(parent_id)
            ordered.append(parent_id)
    return ordered


def resolve_expected_parents(
    locations: list[dict], parents: list[Chunk]
) -> set[str]:
    """按定位符解析期望命中的 parent_id 集合。

    匹配条件：parent.doc_id 等于 loc.doc，且 loc.heading_contains 是
    parent.heading_path 的子串。一个定位符可命中多个 parent（超长小节滑窗）。
    """
    expected: set[str] = set()
    for loc in locations:
        for parent in parents:
            if (
                parent.doc_id == loc["doc"]
                and loc["heading_contains"] in parent.heading_path
            ):
                expected.add(parent.chunk_id)
    return expected


def recalled_parent_set(route_hits: dict[str, list]) -> set[str]:
    """三路召回并集映射出的 parent 集合，用于区分检索缺失与排序失败。"""
    recalled: set[str] = set()
    for hits in route_hits.values():
        for hit in hits:
            recalled.add(child_to_parent_id(hit["chunk_id"]))
    return recalled
