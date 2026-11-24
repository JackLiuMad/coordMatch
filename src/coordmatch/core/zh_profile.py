"""中文语言Profile。

ChineseProfile 的所有值与 contract.py 中的硬编码常量完全一致，
确保向后兼容——现有代码不传入 Profile 时，行为与之前完全相同。

数据源：
  G段: chinese-characters-decomposition（结构类型11种 + 笔画桶5种）
  P段: pypinyin（声母22种 + 韵母37种）
  R段: GF0011-2009 + chinese_dictionary（部首语义6类 + 部首编号202个）
  S段: 语义树（L1=12类, L2=95类, L3=1425类, L4=动态）
"""

from __future__ import annotations

from .language_profile import LanguageProfile, SegmentConfig


ChineseProfile = LanguageProfile(
    lang_code="zh",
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
            sub_dims={"structure": 4, "stroke": 4},
            block_weight=0.05,
            category_counts={"structure_type": 11, "stroke_bucket": 5},
            enabled=True,
            source="chinese-characters-decomposition",
        ),
        "P": SegmentConfig(
            name="P",
            dim=8,
            sub_dims={"initial": 4, "final": 4},
            block_weight=0.05,
            category_counts={"initial": 22, "final": 37, "initial_class": 6, "final_class": 6},
            enabled=True,
            source="pypinyin",
        ),
        "R": SegmentConfig(
            name="R",
            dim=16,
            sub_dims={"semantic": 8, "id": 8},
            block_weight=0.10,
            category_counts={"radical_semantic": 6, "radical_id": 202},
            enabled=True,
            source="GF0011-2009 + chinese_dictionary",
        ),
        "S": SegmentConfig(
            name="S",
            dim=32,
            sub_dims={"L1": 16, "L2": 8, "L3": 6, "L4": 2},
            block_weight=0.25,
            category_counts={"L1": 12, "L2": 95, "L3": 1425, "L4": 180},
            enabled=True,
            source="semantic_tree (同义词词林扩展)",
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
    text_norm_version="tn-v1.0",
)