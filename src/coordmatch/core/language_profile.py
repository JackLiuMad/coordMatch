"""L0.language_profile: 语言适配Profile。

每种语言提供一个 LanguageProfile 实例，包含该语言的全部坐标空间配置。
算法层（球面码、索引、DTW精排）完全复用，数据层通过Profile切换。

架构师三条铁律：
  T1: 预处理离线化——特征提取在离线脚本中完成，实时链路只查表
  T2: Tokenizer边界严格——标点不能成为独立token
  T3: 数据包分包隔离——不同语言的数据包完全隔离
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SegmentConfig:
    """单个段的配置。

    描述一个坐标段（G/P/R/S/L/C）的维度、子层、类别数等参数。
    """
    name: str
    dim: int
    sub_dims: dict[str, int]
    block_weight: float
    category_counts: dict[str, int]
    enabled: bool = True
    source: str = ""

    def sub_dim_list(self) -> list[int]:
        """返回子层维度列表（按 sub_dims 顺序）。"""
        return list(self.sub_dims.values())


@dataclass(frozen=True)
class LanguageProfile:
    """语言适配Profile。

    包含一种语言的全部坐标空间配置参数。
    ChineseProfile 的值与 contract.py 中的硬编码常量完全一致。
    """
    lang_code: str
    seg_offsets: dict[str, tuple[int, int]]
    coord_dims: dict[str, int]
    coord_full_dim: int
    id_total_length: int
    id_seg_lengths: dict[str, int]
    s_segment_chars: int
    s_sub_dims: dict[str, int]
    block_weights: dict[str, float]
    recall_weights: dict[str, float]
    segments: dict[str, SegmentConfig]
    origin_token: str
    active_dims: int = 64
    primary_metric: str = "euclidean"
    text_norm_version: str = "tn-v1.0"

    def segment(self, name: str) -> SegmentConfig:
        """获取指定段的配置。"""
        return self.segments[name]

    def seg_offset(self, name: str) -> tuple[int, int]:
        """获取指定段的ID偏移。"""
        return self.seg_offsets[name]

    def coord_dim(self, name: str) -> int:
        """获取指定段的坐标维度。"""
        return self.coord_dims[name]

    def coord_offset(self, name: str) -> tuple[int, int]:
        """获取指定段的坐标偏移（在192维向量中的位置）。"""
        offset = 0
        for seg_name in ["G", "P", "R", "S", "L", "C"]:
            if seg_name == name:
                return (offset, offset + self.coord_dims[seg_name])
            offset += self.coord_dims[seg_name]
        raise KeyError(f"Unknown segment: {name}")