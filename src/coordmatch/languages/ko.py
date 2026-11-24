"""韩语语言 Profile（KoreanProfile）。

组装韩语的所有坐标空间配置参数。

切分粒度：音节级（与中文字级切分对齐）。
每个 Hangul 音节 = 一个坐标点。

数据源：
  G段: 音节字符 N-gram 哈希（2-gram 1024类 + 3-gram 1024类）
  P段: 韩语音素分类（初声6类 + 中声6类）
  R段: 初声语义哈希6类 + 终声分类8类
  S段: 确定性哈希降级（L1=25类, L2/L3/L4=0）
       韩语无 WordNet 数据，S段使用 hash(syllable)%25 降级方案。
"""

from __future__ import annotations

from ..core.language_profile import LanguageProfile, SegmentConfig
from ..primitives.tokenizers.ko import KoreanTokenizer
from ..primitives.normalizer.normalizers.ko import KoreanNormalizer


KoreanProfile = LanguageProfile(
    lang_code="ko",
    seg_offsets={
        "G": (0, 2),
        "P": (2, 4),
        "R": (4, 7),
        "S": (7, 13),
        "L": (13, 17),
        "C": (17, 21),
    },
    coord_dims={
        "G": 8,
        "P": 8,
        "R": 16,
        "S": 32,
        "L": 64,
        "C": 64,
    },
    coord_full_dim=192,
    id_total_length=21,
    id_seg_lengths={
        "G": 2,
        "P": 2,
        "R": 3,
        "S": 6,
        "L": 4,
        "C": 4,
    },
    s_segment_chars=6,
    s_sub_dims={"L1": 16, "L2": 8, "L3": 6, "L4": 2},
    block_weights={"g": 0.05, "p": 0.05, "r": 0.10, "s": 0.25, "l": 0.0, "c": 0.0},
    recall_weights={"trie": 0.2, "inv": 0.3, "n2": 0.25, "n3": 0.25},
    segments={
        "G": SegmentConfig(
            name="G",
            dim=8,
            sub_dims={"2gram": 4, "3gram": 4},
            block_weight=0.05,
            category_counts={"2gram": 1024, "3gram": 1024},
            enabled=True,
            source="Character type N-gram SHA256 hash",
        ),
        "P": SegmentConfig(
            name="P",
            dim=8,
            sub_dims={"consonant_class": 4, "vowel_class": 4},
            block_weight=0.05,
            category_counts={"consonant_class": 6, "vowel_class": 6},
            enabled=True,
            source="Korean phonetic classification (initial + medial)",
        ),
        "R": SegmentConfig(
            name="R",
            dim=16,
            sub_dims={"initial_semantic": 8, "final_class": 8},
            block_weight=0.10,
            category_counts={"initial_semantic": 6, "final_class": 8},
            enabled=True,
            source="Initial semantic hash + final consonant classification",
        ),
        "S": SegmentConfig(
            name="S",
            dim=32,
            sub_dims={"L1": 16, "L2": 8, "L3": 6, "L4": 2},
            block_weight=0.25,
            category_counts={"L1": 25},
            enabled=True,
            source="Deterministic hash degradation (no Korean WordNet available)",
        ),
        "L": SegmentConfig(
            name="L",
            dim=64,
            sub_dims={},
            block_weight=0.0,
            category_counts={},
            enabled=False,
            source="路径2预留",
        ),
        "C": SegmentConfig(
            name="C",
            dim=64,
            sub_dims={},
            block_weight=0.0,
            category_counts={},
            enabled=False,
            source="路径2预留",
        ),
    },
    origin_token="영",
    active_dims=64,
    primary_metric="euclidean",
    text_norm_version="tn-ko-v1.0",
)