"""英文语言 Profile（EnglishProfile）。

组装英文的所有坐标空间配置参数。
所有值与设计文档 docs/multilingual_design.md v1.1 一致。

数据源：
  G段: N-gram哈希（2-gram 1024类 + 3-gram 1024类）
  P段: CMUdict（辅音分类6类 + 元音分类6类）
  R段: Porter Stemmer（词干语义6类 + 词缀类型8类）
  S段: WordNet（L1=25类, L2/L3/L4=动态）
"""

from __future__ import annotations

from ..core.language_profile import LanguageProfile, SegmentConfig
from ..primitives.tokenizers.en import EnglishTokenizer
from ..primitives.normalizer.normalizers.en import EnglishNormalizer


EnglishProfile = LanguageProfile(
    lang_code="en",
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
            source="N-gram SHA256 hash",
        ),
        "P": SegmentConfig(
            name="P",
            dim=8,
            sub_dims={"consonant": 4, "vowel": 4},
            block_weight=0.05,
            category_counts={"consonant": 6, "vowel": 6},
            enabled=True,
            source="CMUdict",
        ),
        "R": SegmentConfig(
            name="R",
            dim=16,
            sub_dims={"stem_semantic": 8, "affix_type": 8},
            block_weight=0.10,
            category_counts={"stem_semantic": 6, "affix_type": 8},
            enabled=True,
            source="Porter Stemmer + SHA256 hash",
        ),
        "S": SegmentConfig(
            name="S",
            dim=32,
            sub_dims={"L1": 16, "L2": 8, "L3": 6, "L4": 2},
            block_weight=0.25,
            category_counts={"L1": 25},
            enabled=True,
            source="WordNet synset mapping",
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
    origin_token="zero",
    active_dims=64,
    primary_metric="euclidean",
    text_norm_version="tn-en-v1.0",
)