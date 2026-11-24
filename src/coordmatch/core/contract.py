"""L0.contract: 所有跨层传递的数据结构（dataclass / pydantic）。

L0 只依赖标准库 + pydantic，不依赖 numpy。
numpy 数组字段用 Any 类型标注，实际类型由 L1/L2 保证。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


# ── ID 段偏移（id_spec.md §2，情形 B，T0-1b 冻结）──────────────────
SEG_OFFSETS: dict[str, tuple[int, int]] = {
    "G": (0, 2),
    "P": (2, 4),
    "R": (4, 7),
    "S": (7, 13),
    "L": (13, 17),
    "C": (17, 21),
}
ID_TOTAL_LENGTH = 21
S_SEGMENT_CHARS = 6

# ── 坐标维度分配（coordinate_spec.md §2）──────────────────────────
COORD_DIMS = {
    "G": 8,
    "P": 8,
    "R": 16,
    "S": 32,   # L1(16) + L2(8) + L3(6) + L4(2)
    "L": 64,   # 路径2 预留，路径1 全零
    "C": 64,   # 路径2 预留，路径1 全零
}
COORD_FULL_DIM = 192  # 8+8+16+32+64+64

# S 段子层维度
S_SUB_DIMS = {"L1": 16, "L2": 8, "L3": 6, "L4": 2}

# ── 块权重（方案 §5.1.2，归一化步骤 2）────────────────────────────
DEFAULT_BLOCK_WEIGHTS: dict[str, float] = {
    "g": 0.05, "p": 0.05, "r": 0.10, "s": 0.25, "l": 0.0, "c": 0.0,
}

DEFAULT_RECALL_WEIGHTS: dict[str, float] = {
    "trie": 0.2, "inv": 0.3, "n2": 0.25, "n3": 0.25,
}


# ── P 段拼音映射表（id_spec.md §4，pypinyin 数据源）──────────────────
# 声母有序列表（22 种，索引用于球面码 4 维）
P_INITIAL_LIST: tuple[str, ...] = (
    "", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
)
P_INITIAL_TO_INDEX: dict[str, int] = {ini: i for i, ini in enumerate(P_INITIAL_LIST)}
P_INITIAL_COUNT = len(P_INITIAL_LIST)  # 22

# 韵母有序列表（37 种，索引用于球面码 4 维）
P_FINAL_LIST: tuple[str, ...] = (
    "", "a", "o", "e", "i", "u", "v", "ai", "ei", "uei", "ao", "ou",
    "iou", "ia", "ie", "iao", "ve", "ua", "uai", "uo", "er", "an",
    "ian", "uan", "van", "en", "in", "uen", "vn", "ang", "iang", "uang",
    "eng", "ing", "ong", "iong", "ueng",
)
P_FINAL_TO_INDEX: dict[str, int] = {fin: i for i, fin in enumerate(P_FINAL_LIST)}
P_FINAL_COUNT = len(P_FINAL_LIST)  # 37

# 声母分类 → 6 类（按发音部位，用于 ID IF_COMBINE）
P_INITIAL_CLASS: dict[str, int] = {
    "":  5,  # 零声母
    "b": 0, "p": 0, "m": 0, "f": 0,       # 唇音
    "d": 1, "t": 1, "n": 1, "l": 1,       # 舌尖中
    "g": 2, "k": 2, "h": 2,               # 舌根
    "j": 3, "q": 3, "x": 3,               # 舌面
    "zh": 4, "ch": 4, "sh": 4, "r": 4,    # 翘舌
    "z": 4, "c": 4, "s": 4,               # 平舌（归入翘舌+平舌类）
}
P_INITIAL_CLASS_COUNT = 6

# 韵母分类 → 6 类（按结构，用于 ID IF_COMBINE）
P_FINAL_CLASS: dict[str, int] = {
    "":  5,  # 空韵母
    # 单韵母
    "a": 0, "o": 0, "e": 0, "i": 0, "u": 0, "v": 0,
    # 复韵母1
    "ai": 1, "ei": 1, "uei": 1, "ao": 1, "ou": 1, "iou": 1,
    # 复韵母2
    "ia": 2, "ie": 2, "iao": 2, "ve": 2, "ua": 2, "uai": 2, "uo": 2, "er": 2,
    # 鼻韵母 an 系
    "an": 3, "ian": 3, "uan": 3, "van": 3, "en": 3, "in": 3, "uen": 3, "vn": 3,
    # 鼻韵母 ang 系
    "ang": 4, "iang": 4, "uang": 4, "eng": 4, "ing": 4, "ong": 4, "iong": 4, "ueng": 4,
}
P_FINAL_CLASS_COUNT = 6

# IF_COMBINE: (initial_class, final_class) → Base36 1 字符
# 6×6=36 → Base36 刚好覆盖
_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IF_COMBINE: dict[tuple[int, int], str] = {
    (i, j): _BASE36[i * P_FINAL_CLASS_COUNT + j]
    for i in range(P_INITIAL_CLASS_COUNT)
    for j in range(P_FINAL_CLASS_COUNT)
}

# P 段坐标子维度
P_SUB_DIMS = {"initial": 4, "final": 4}  # 声母 4 维 + 韵母 4 维 = 8 维

# ── G 段（字形）坐标参数 ───────────────────────────────────────────
G_STRUCTURE_TYPE_COUNT = 11   # 11 种结构类型（独体/左右/上下/全包围/左中右/上中下/交叉/上包下/四叠/左中右变体/未知）
G_STROKE_BUCKET_COUNT = 5     # 5 个笔画桶（1-5/6-10/11-15/16-20/21+）
G_SUB_DIMS = {"structure": 4, "stroke": 4}  # 结构 4 维 + 笔画 4 维 = 8 维

# ── R 段（部首）坐标参数 ───────────────────────────────────────────
R_RADICAL_SEMANTIC_COUNT = 6  # 6 种部首语义分类（按部首笔画数：1-3/4-6/7-9/10-12/13-15/16+）
R_RADICAL_ID_COUNT = 202      # 201 主部首 + 1 未覆盖（0）
R_SUB_DIMS = {"semantic": 8, "id": 8}  # 语义 8 维 + 编号 8 维 = 16 维


# ── SpaceVersion ──────────────────────────────────────────────────
@dataclass(frozen=True)
class SpaceVersion:
    """坐标空间的一次冻结快照。"""
    version_id: str
    origin_char: str = "零"
    active_dims: int = 64
    primary_metric: str = "euclidean"
    block_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_BLOCK_WEIGHTS)
    )
    recall_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RECALL_WEIGHTS)
    )
    text_norm_version: str = "tn-v1.0"
    sphere_actual_sizes: dict[str, int] = field(default_factory=dict)
    sphere_errors: dict[str, dict[str, Any]] = field(default_factory=dict)
    seg_rules: dict[str, Any] = field(default_factory=dict)
    data_sources: dict[str, Any] = field(default_factory=dict)
    lc_enabled: bool = False


# ── 球面码 PoC 相关 ───────────────────────────────────────────────
@dataclass(frozen=True)
class SphereLayerSpec:
    """球面码某一层的规格（附录 A6）。"""
    layer: str
    dim: int
    n: int
    bases: tuple[int, ...]


@dataclass(frozen=True)
class SphereErrorResult:
    """球面码某一层误差实测结果与分档（5.1.1）。"""
    layer: str
    n: int
    dim: int
    min_dist: float
    max_dist: float
    mean_dist: float
    fluctuation: float
    upper: float
    status: str


# ── 字特征（T2 产出 char_features.parquet 的行模型）────────────────
@dataclass(frozen=True)
class CharFeatures:
    """单字特征（方案 §3.3 char_features schema）。"""
    char: str
    # G 段
    structure_type_code: str       # 1 字符，M1b 占位 "0"
    stroke_bucket: str             # 1 字符，M1b 占位 "0"
    # P 段
    initial_class: int             # 声母分类号 0-5（P_INITIAL_CLASS）
    final_class: int               # 韵母分类号 0-5（P_FINAL_CLASS）
    tone_code: str                 # "1"-"5"
    primary_initial: str           # 主声母（pypinyin 原始）
    primary_final: str             # 主韵母（pypinyin 原始）
    primary_tone: str              # 主声调
    # R 段
    radical_semantic_code: str     # 1 字符，M1b 占位 "0"
    radical_id_bucket: int         # 0-99，M1b 占位 0
    # S 段
    semantic_path_code: str        # 6 字符 Base36
    l1_id: int
    l2_id: int
    l3_id: int
    l4_id: int
    # 元数据
    word_class: str                # 词性，M1b 占位 ""
    is_polysemy: bool
    is_uncovered: bool
    source_hash: str


# ── 字坐标（T2 产出 char_coordinate.parquet 的行模型）──────────────
@dataclass(frozen=True)
class CharCoordinate:
    """单字坐标（方案 §3.3 char_coordinate schema）。

    numpy 数组字段用 Any 标注（L0 不依赖 numpy）。
    实际类型: np.ndarray, dtype=float32, C-contiguous。
    """
    char: str
    coord_g: Any                   # np.ndarray (8,) float32
    coord_p: Any                   # np.ndarray (8,) float32
    coord_r: Any                   # np.ndarray (16,) float32
    coord_s: Any                   # np.ndarray (32,) float32
    coord_l: Any                   # np.ndarray (64,) float32, 全零
    coord_c: Any                   # np.ndarray (64,) float32, 全零
    coord_full: Any                # np.ndarray (192,) float32
    coord_id: str                  # 21 字符
    is_polyphone: bool
    is_polysemy: bool
    word_class: str
    is_uncovered: bool
    source_hash: str


# ── 字 ID 映射（T3 产出 char_id_map.parquet 的行模型）──────────────
@dataclass(frozen=True)
class CharIdEntry:
    """单字 ID 映射（方案 §3.3 char_id_map schema）。"""
    char: str
    coord_id: str                  # 21 字符
    is_uncovered: bool

# ── 匹配结果（跨层契约，L0.contract）──────────────────────────────────
@dataclass(frozen=True)
class MatchResult:
    """单条匹配结果（路径1 和 BM25 共用）。"""
    entry_id: str
    content_text: str
    distance_primary: float
    distance_euclidean: float
    distance_cosine: float
    rank: int
    entry_match_start: int = 0
    entry_match_end: int = 0
    kb_id: str = ""
    shard_id: str = ""
    source_file: str = ""


@dataclass(frozen=True)
class MatchResponse:
    """匹配响应（路径1 和 BM25 共用）。"""
    query_raw: str
    query_normalized: str
    uncovered_chars: list[str]
    results: list[MatchResult]
    total_candidates: int