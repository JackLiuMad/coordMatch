"""日语语言 Profile（JapaneseProfile）。

组装日语的所有坐标空间配置参数。
所有值与设计文档 docs/multilingual_design.md v1.1 一致。

数据源：
  G段: 字符类型N-gram哈希（2-gram 1024类 + 3-gram 1024类）
  P段: 假名音素分类（辅音行7类 + 元音段5类）
  R段: 汉字部首SHA256哈希6类 + 假名行段8类
  S段: 日本语WordNet（L1=25类, L2/L3/L4=动态）
"""

from __future__ import annotations

from ..core.language_profile import LanguageProfile, SegmentConfig
from ..primitives.tokenizers.ja import JapaneseTokenizer
from ..primitives.normalizer.normalizers.ja import JapaneseNormalizer


JapaneseProfile = LanguageProfile(
    lang_code="ja",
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
            sub_dims={"consonant_row": 4, "vowel_col": 4},
            block_weight=0.05,
            category_counts={"consonant_row": 7, "vowel_col": 5},
            enabled=True,
            source="Kana phonetic classification",
        ),
        "R": SegmentConfig(
            name="R",
            dim=16,
            sub_dims={"radical_semantic": 8, "kana_row": 8},
            block_weight=0.10,
            category_counts={"radical_semantic": 6, "kana_row": 8},
            enabled=True,
            source="Kanji radical hash + kana row classification",
        ),
        "S": SegmentConfig(
            name="S",
            dim=32,
            sub_dims={"L1": 16, "L2": 8, "L3": 6, "L4": 2},
            block_weight=0.25,
            category_counts={"L1": 25},
            enabled=True,
            source="Japanese WordNet synset mapping",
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
    origin_token="零",
    active_dims=64,
    primary_metric="euclidean",
    text_norm_version="tn-ja-v1.0",
)