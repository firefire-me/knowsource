"""知源 KnowSource 集中配置。

所有易变参数（切分尺寸、检索路数、阈值等）都在这里声明，
作为 M2 策略 A/B 实验的变量来源，禁止散落到执行器代码中。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SYNONYMS_PATH = DATA_DIR / "synonyms.json"
EVAL_SET_PATH = DATA_DIR / "eval_set.json"


@dataclass(frozen=True)
class ChunkConfig:
    """两级切分参数（字符数）。"""

    # 默认 100/30：语料小节平均 72 字，该设置让较长小节真实触发多 child 切分；
    # 80/120/200 等候选值在 M2 通过 chunk 尺寸 A/B 实验用 Hit@k 数据裁决
    child_size: int = 100
    child_overlap: int = 30
    parent_max: int = 800


@dataclass(frozen=True)
class EmbedConfig:
    """HashingEmbedder 参数。维度固定后不可中途更改，否则向量空间失效。"""

    dim: int = 1024


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class RetrievalConfig:
    per_route_topn: int = 10      # 每路召回条数
    rrf_k: int = 60               # RRF 平滑常数
    final_topk: int = 5           # rerank 后保留的 child 数量
    prf_topn: int = 3             # PRF 初检取几个 child 挖扩展词
    prf_max_new_terms: int = 4    # PRF 最多注入几个新高 IDF 词


@dataclass(frozen=True)
class GeneratorConfig:
    # parent 最佳句的查询词覆盖率低于该值则不产出引用，过滤弱相关噪声 citation
    citation_min_coverage: float = 0.10


@dataclass(frozen=True)
class GuardrailConfig:
    # rerank 归一化分数低于该值即拒答。
    # 离线 200 题扫描最优：t=0.14（F1=0.970 准确率=0.945，FP=7 FN=4）。
    # 启用 bge-m3 在线后分数分布不同，可临时下调（见 cli eval 的阈值扫描输出）。
    reject_threshold: float = 0.14
    # 抽取答案最多保留几句原文
    max_evidence_sentences: int = 3


@dataclass(frozen=True)
class EvalConfig:
    """离线评测参数（M2）。检索指标在 parent 小节级计算。"""

    # Hit@k / nDCG@k 取用的 k 列表
    hit_k_values: tuple[int, ...] = (1, 3, 5)
    # 阈值扫描区间与步长，覆盖当前 0.13 两侧的干净分界带
    threshold_scan_min: float = 0.05
    threshold_scan_max: float = 0.30
    threshold_scan_step: float = 0.01
    # key_points 覆盖率低于该值视为生成缺口（generation_gap）
    generation_gap_below: float = 1.0


@dataclass(frozen=True)
class Settings:
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    guardrail: GuardrailConfig = field(default_factory=GuardrailConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


SETTINGS = Settings()
