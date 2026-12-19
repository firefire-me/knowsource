"""确定性中文分词器：词级停用词 + 领域词典 + 正向最大匹配 + bigram 回退。

设计原则：
- 纯标准库实现，同输入必得同输出，不依赖任何外部 NLP 库
- BM25、HashingEmbedder、StructureIndex 共用同一套分词，三路词项空间可比
- 英文/数字：保持原逻辑（小写化，支持小数）
- 中文：词典词优先（间夜、差旅费、股权激励...），匹配不到的字做相邻 bigram
- 停用词：词级 600+（data/stopwords_zh.txt），而非字级
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from ..settings import PROJECT_ROOT

# 连续英文/数字串，支持小数；匹配后整体小写化
_EN_NUM = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
# 连续中文段
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")

# 字级功能字：在进入 bigram 阶段之前剔除，避免"的公""在三"这类噪声
# 比词级停用词多了一层保护，因为 bigram 阶段不会再检查词级停用词
_CHAR_STOP = frozenset(
    "的 了 是 在 与 和 等 按 由 为 对 或 及 之 其 以 于 中 内 后 前 时 并 且 而 "
    "个 每 该 此 将 被 把 从 向 到 让 给 上 下 不 也 都 就 还 又".split()
)


def _load_set(path: Path) -> frozenset[str]:
    """加载 .txt 词表：# 开头为注释，空行忽略，其余每行一个词。"""
    if not path.exists():
        return frozenset()
    words: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#") and len(w) >= 2:
            words.append(w)
    return frozenset(words)


def _load_dict(path: Path) -> list[str]:
    """加载领域词典，按词长降序排列（正向最大匹配需要先尝试长词）。"""
    words = list(_load_set(path))
    words.sort(key=len, reverse=True)
    return words


_STOP_WORDS = _load_set(PROJECT_ROOT / "data" / "stopwords_zh.txt")
_DOMAIN_DICT = _load_dict(PROJECT_ROOT / "data" / "domain_dict.txt")


@lru_cache(maxsize=1)
def _build_dict_trie() -> tuple[list[str], set[str], int]:
    """构建匹配辅助结构：降序词表 + 集合 + 最大词长。"""
    return _DOMAIN_DICT, set(_DOMAIN_DICT), max((len(w) for w in _DOMAIN_DICT), default=1)


def _fmm_tokenize(cjk_text: str) -> list[str]:
    """正向最大匹配（最多 4 字）：领域词典优先，同时产出子 bigram，逐字推进。

    核心规则：
    1. 逐字检查：每个位置都从长到短尝试领域词典匹配（先 4 字、3 字、2 字），
       不匹配的单字走相邻 bigram，功能字直接跳过。
    2. 词典命中时同时产出**所有子 bigram**（长词的每个相邻 2 字对）：
       - BM25 精确词匹配（命中"年终奖"）
       - HashingEmbedder 保证 anchor 和 related 有交集（related 文本没命中长词但
         能靠 bigram "年终"/"终奖" 与 anchor 交集，不会余弦相似度归零）
    3. 词级停用词在最后统一过滤，避免污染词典匹配决策。
    """
    MAX_LEN = 4
    # 按词长分组（3 字和 4 字实际没区别，只是加载方便）
    word_lens = {}
    for w in _DOMAIN_DICT:
        if 2 <= len(w) <= MAX_LEN:
            word_lens.setdefault(len(w), set()).add(w)

    tokens: list[str] = []
    i = 0
    n = len(cjk_text)

    while i < n:
        # 功能字直接跳过，不计入任何 token
        if cjk_text[i] in _CHAR_STOP:
            i += 1
            continue

        # 从长到短尝试词典匹配
        matched: str | None = None
        for k in range(min(MAX_LEN, n - i), 1, -1):  # 4→3→2
            cand = cjk_text[i : i + k]
            if cand in word_lens.get(k, frozenset()):
                matched = cand
                break

        if matched:
            # 命中词典词 → 收长词；3/4 字词同时收所有子 bigram
            # （2 字词本身就是 bigram 级别，无需再产子 bigram）
            tokens.append(matched)
            if len(matched) > 2:
                for j in range(len(matched) - 1):
                    tokens.append(matched[j] + matched[j + 1])
            i += len(matched)
        else:
            # 没命中 → 单字 bigram（和下一个非功能字配对）
            j = i + 1
            while j < n and cjk_text[j] in _CHAR_STOP:
                j += 1
            if j < n:
                tokens.append(cjk_text[i] + cjk_text[j])
            else:
                tokens.append(cjk_text[i])  # 尾部孤字
            i += 1

    return [t for t in tokens if t not in _STOP_WORDS]


def tokenize(text: str) -> list[str]:
    """把文本切成可索引词项。

    - 英文/数字：``VPN`` → ``vpn``，``500`` → ``500``，``1.5`` → ``1.5``
    - 中文：正向最大匹配（领域词典优先）+ 词级停用词过滤 + bigram 回退
    """
    tokens: list[str] = [m.group(0).lower() for m in _EN_NUM.finditer(text)]

    for run_match in _CJK_RUN.finditer(text):
        tokens.extend(_fmm_tokenize(run_match.group(0)))

    return tokens


def unique_terms(text: str) -> set[str]:
    """去重后的词项集合，供覆盖率/标题匹配使用。"""
    return set(tokenize(text))
