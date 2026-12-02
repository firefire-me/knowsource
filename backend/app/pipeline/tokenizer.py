"""确定性分词器：中文字符 bi-gram + 英文/数字单词。

BM25 与 HashingEmbedder 共用同一套分词，保证两路检索的词项空间可比。
纯标准库实现，同输入必得同输出，不依赖任何模型或网络。
"""
from __future__ import annotations

import re

# 连续英文/数字串，支持小数（如 1.5）；匹配后整体小写化
_EN_NUM = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
# 连续中文段
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")

# 高频功能字，成 bigram 前剔除，避免「的公」「在三」这类噪声词项
_STOP_CHARS = frozenset(
    "的 了 是 在 与 和 等 按 由 为 对 或 及 之 其 以 于 中 内 后 前 时 并 且 而 "
    "个 每 该 此 将 被 把 从 向 到 让 给 上 下 不 也 都 就 还 又".split()
)


def tokenize(text: str) -> list[str]:
    """把文本切成可索引词项。

    - 英文/数字：``VPN`` → ``vpn``，``500`` → ``500``，保留符号原值便于精确断言
    - 中文：剔除功能字后做相邻字 bi-gram；单字成段时退化为 unigram
    """
    tokens: list[str] = [m.group(0).lower() for m in _EN_NUM.finditer(text)]

    for run_match in _CJK_RUN.finditer(text):
        chars = [ch for ch in run_match.group(0) if ch not in _STOP_CHARS]
        if len(chars) == 1:
            tokens.append(chars[0])
            continue
        for i in range(len(chars) - 1):
            tokens.append(chars[i] + chars[i + 1])
    return tokens


def unique_terms(text: str) -> set[str]:
    """去重后的词项集合，供覆盖率/标题匹配使用。"""
    return set(tokenize(text))
