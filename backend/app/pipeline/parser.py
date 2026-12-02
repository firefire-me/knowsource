"""Markdown 解析器：提取标题层级、正文与文档级 acl_tags。

只支持本项目语料用到的子集：#/##/### 标题、> 引用块、普通段落。
不引入 markdown 依赖，规则透明可单测。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Document, Section

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_ACL_LINE = re.compile(r"acl_tags\s*:\s*(\[.*\])")


def parse_markdown(content: str, doc_id: str, title: str) -> Document:
    acl_tags: list[str] = []
    # 当前各级标题，索引 0/1/2 对应 #/##/###
    headings: list[str] = ["", "", ""]
    buffers: list[list[str]] = [[], [], []]  # 每个级别正在累积的正文
    sections: list[Section] = []

    def flush(level: int) -> None:
        """把某个级别缓冲区的正文落成一个 Section。"""
        text = "\n".join(buffers[level]).strip()
        path = tuple(h for h in headings[: level + 1] if h)
        if text and path:
            sections.append(Section(heading_path=path, text=text))
        buffers[level].clear()

    for raw_line in content.splitlines():
        line = raw_line.rstrip()
        heading = _HEADING.match(line)
        if heading:
            level = len(heading.group(1)) - 1
            # 标题切换前，先落盘更深层级与当前层级累积的正文
            for lv in range(2, level - 1, -1):
                flush(lv)
            headings[level] = heading.group(2)
            # 进入新标题时清空比它深的标题
            for lv in range(level + 1, 3):
                headings[lv] = ""
            continue

        if line.startswith(">"):
            acl = _ACL_LINE.search(line)
            if acl:
                try:
                    acl_tags = [str(t) for t in json.loads(acl.group(1))]
                except json.JSONDecodeError:
                    acl_tags = []
            continue  # 引用块不进正文

        if not line:
            continue

        # 正文归入当前最深的已声明标题层级
        deepest = max((lv for lv, h in enumerate(headings) if h), default=-1)
        if deepest >= 0:
            buffers[deepest].append(line)

    for lv in range(3):
        flush(lv)

    return Document(
        doc_id=doc_id,
        title=title,
        acl_tags=tuple(acl_tags),
        sections=tuple(sections),
    )


def parse_file(path: Path) -> Document:
    doc_id = path.stem
    return parse_markdown(path.read_text(encoding="utf-8"), doc_id=doc_id, title=doc_id)
