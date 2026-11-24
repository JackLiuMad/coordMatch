"""L1.pipeline.segmenter: 条目切分（T6 步骤 4）。

按行切分文本为条目，每行一个条目。
空行跳过。
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """切分后的条目。"""
    entry_id: str
    content: str
    line_num: int


def segment_text(text: str, kb_id: str, doc_id: str = "") -> list[Segment]:
    """按行切分文本为条目。

    空行跳过。entry_id = {kb_id}_{doc_id}_{line_num:06d}（doc_id 为空时退化为 {kb_id}_{line_num:06d}）。
    """
    segments = []
    prefix = f"{kb_id}_{doc_id}" if doc_id else kb_id
    for i, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        if not stripped:
            continue
        entry_id = f"{prefix}_{i:06d}"
        segments.append(Segment(entry_id=entry_id, content=stripped, line_num=i))
    return segments