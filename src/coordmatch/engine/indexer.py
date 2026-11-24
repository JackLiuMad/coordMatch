"""L1.pipeline.indexer: 建索引（T6 步骤 7-10）。

对每个条目：
  1. 坐标化（查 char_coordinate.csv 获取每字坐标）
  2. ID 生成（查 char_id_map.csv 获取每字 ID）
  3. 未登录字检测 → quality_flag='degraded'
  4. 写入 SQLite DB（kb_entry + seg_inverted + entry_char_set）
"""

from __future__ import annotations
import csv
import hashlib

import sqlite3
from pathlib import Path
from dataclasses import dataclass

from ..storage.store import Store
from ..core.contract import SEG_OFFSETS
from ..engine.bloom_index import compute_ngram_bloom


@dataclass(frozen=True)
class IndexResult:
    """单条目索引结果。"""
    entry_id: str
    char_count: int
    uncovered_count: int
    quality_flag: str


class Indexer:
    """索引器：坐标化 + ID 生成 + 写入 DB。"""

    def __init__(
        self,
        store: Store,
        char_id_map: dict[str, str],
        space_version: str,
        text_norm_version: str,
    ):
        self.store = store
        self.char_id_map = char_id_map
        self.space_version = space_version
        self.text_norm_version = text_norm_version

    @staticmethod
    def load_char_id_map(path: Path) -> dict[str, str]:
        """加载 char_id_map.csv → {char: coord_id}。"""
        result = {}
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                result[row["char"]] = row["coord_id"]
        return result

    def index_entry(
        self,
        entry_id: str,
        kb_id: str,
        norm_text: str,
        raw_text: str,
        norm_offset_map: list[dict],
        coord_seq_ref: str = "",
        file_id: str | None = None,
        shard_id: str | None = None,
    ) -> IndexResult:
        """索引单个条目。"""
        id_sequence = []
        uncovered_count = 0

        for ch in norm_text:
            if ch in self.char_id_map:
                id_sequence.append(self.char_id_map[ch])
            else:
                id_sequence.append("??" * 10 + "?")
                uncovered_count += 1

        quality_flag = "degraded" if uncovered_count > 0 else "normal"
        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

        self.store.insert_kb_entry(
            entry_id=entry_id,
            kb_id=kb_id,
            content_text=norm_text,
            content_raw=raw_text,
            content_hash=content_hash,
            norm_offset_map=norm_offset_map,
            coord_seq_ref=coord_seq_ref,
            id_sequence=id_sequence,
            space_version=self.space_version,
            text_norm_version=self.text_norm_version,
            quality_flag=quality_flag,
            file_id=file_id,
            shard_id=shard_id,
        )

        for pos, ch in enumerate(norm_text):
            if ch in self.char_id_map:
                coord_id = self.char_id_map[ch]
                s_start, s_end = SEG_OFFSETS["S"]
                s_code = coord_id[s_start:s_end]
                self.store.insert_seg_inverted("S", s_code, entry_id, pos)
            self.store.insert_entry_char_set(entry_id, ch)

        for n in (2, 3):
            sig = compute_ngram_bloom(id_sequence, n)
            self.store.insert_ngram_signature(entry_id, n, sig.tobytes())

        return IndexResult(
            entry_id=entry_id,
            char_count=len(norm_text),
            uncovered_count=uncovered_count,
            quality_flag=quality_flag,
        )