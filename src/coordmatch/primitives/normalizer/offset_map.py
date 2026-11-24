"""L1.normalize.offset_map: 偏移映射数据结构（text_normalization_spec.md §2）。

偏移映射记录"规范化后文本位置"与"原始文本位置"的对应关系。
三种关系：
  1-1: 普通字符，norm_pos ↔ raw_pos 一一对应
  N-1: 合并（如繁简/异体），多个 raw_pos → 一个 norm_pos
  1-0: 跳过（如标点/零宽），raw_pos 无对应 norm_pos
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Union


@dataclass(frozen=True)
class OffsetEntry:
    """单条偏移映射记录。"""
    norm_pos: int | None       # None 表示 1-0（跳过）
    raw_pos: Union[int, list[int]]  # int=1-1, list=N-1
    type: str                  # "1-1", "N-1", "1-0"

    def to_dict(self) -> dict:
        return {"norm_pos": self.norm_pos, "raw_pos": self.raw_pos, "type": self.type}


class OffsetMap:
    """偏移映射集合。"""

    def __init__(self, entries: list[OffsetEntry] | None = None):
        self.entries: list[OffsetEntry] = entries or []

    def add(self, entry: OffsetEntry) -> None:
        self.entries.append(entry)

    def to_list(self) -> list[dict]:
        return [e.to_dict() for e in self.entries]

    @property
    def raw_length(self) -> int:
        """原始文本长度（含跳过的字符）。"""
        max_raw = 0
        for e in self.entries:
            if isinstance(e.raw_pos, list):
                max_raw = max(max_raw, max(e.raw_pos))
            else:
                max_raw = max(max_raw, e.raw_pos)
        return max_raw + 1

    @property
    def norm_length(self) -> int:
        """规范化后文本长度。"""
        max_norm = -1
        for e in self.entries:
            if e.norm_pos is not None:
                max_norm = max(max_norm, e.norm_pos)
        return max_norm + 1

    def raw_to_norm(self, raw_pos: int) -> int | None:
        """原始位置 → 规范化位置（1-0 返回 None）。"""
        for e in self.entries:
            if isinstance(e.raw_pos, list):
                if raw_pos in e.raw_pos:
                    return e.norm_pos
            elif e.raw_pos == raw_pos:
                return e.norm_pos
        return None

    def norm_to_raw(self, norm_pos: int) -> Union[int, list[int], None]:
        """规范化位置 → 原始位置。"""
        for e in self.entries:
            if e.norm_pos == norm_pos:
                return e.raw_pos
        return None