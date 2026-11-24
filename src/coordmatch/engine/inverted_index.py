"""L1.matcher.inverted_index: 内存倒排索引（T7 召回路 2 优化）。

将 seg_inverted 表加载到内存，避免 SQL 查询开销。
结构：dict[(seg_name, seg_code) → (entry_ids: np.ndarray, positions: np.ndarray)]。
"""

from __future__ import annotations
import sqlite3
from collections import defaultdict

import numpy as np

from coordmatch.core.contract import SEG_OFFSETS


class InvertedIndex:
    """内存倒排索引。"""

    def __init__(self):
        self._index: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._index_tmp: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
        self._entry_kb: dict[str, str] = {}

    def add_entry(
        self, entry_id: str, kb_id: str,
        id_sequence: list[str],
    ) -> None:
        """添加条目：对 id_sequence 中每个字符 ID 提取 S 段，建立倒排。"""
        self._entry_kb[entry_id] = kb_id
        s_start, s_end = SEG_OFFSETS["S"]
        for pos, cid in enumerate(id_sequence):
            if len(cid) >= s_end:
                s_seg = cid[s_start:s_end]
                self._index_tmp[("S", s_seg)].append((entry_id, pos))

    def _finalize(self) -> None:
        """把临时列表转为 numpy 数组（entry_ids + positions 分离）。"""
        for key, lst in self._index_tmp.items():
            if lst:
                eids = np.array([e for e, _ in lst], dtype=object)
                pos = np.array([p for _, p in lst], dtype=np.int32)
                self._index[key] = (eids, pos)
        self._index_tmp = defaultdict(list)

    def build_from_entries(
        self, entries: list[tuple[str, str, list[str]]],
    ) -> None:
        """批量构建：entries = [(entry_id, kb_id, id_sequence), ...]。"""
        self._index = {}
        self._index_tmp = defaultdict(list)
        self._entry_kb = {}
        for entry_id, kb_id, id_seq in entries:
            self.add_entry(entry_id, kb_id, id_seq)
        self._finalize()

    def build_from_db(self, db_conn: sqlite3.Connection) -> None:
        """从 DB 的 seg_inverted + kb_entry 表构建。"""
        cursor = db_conn.execute("SELECT entry_id, kb_id FROM kb_entry")
        for row in cursor:
            self._entry_kb[row[0]] = row[1]

        cursor = db_conn.execute(
            "SELECT seg_name, seg_code, entry_id, position FROM seg_inverted"
        )
        for row in cursor:
            self._index_tmp[(row[0], row[1])].append((row[2], row[3]))
        self._finalize()

    def query(
        self, seg_name: str, seg_code: str,
        position: int, window: int = 10,
        kb_filter: set[str] | None = None,
    ) -> list[tuple[str, int]]:
        """查询：返回匹配 seg_code 且位置在 position±window 内的 (entry_id, entry_pos)。"""
        entry_ids, positions = self._index.get((seg_name, seg_code), (None, None))
        if entry_ids is None:
            return []
        mask = np.abs(positions - position) <= window
        results: list[tuple[str, int]] = []
        for i in np.where(mask)[0]:
            eid = entry_ids[i]
            if kb_filter is None or self._entry_kb.get(eid) in kb_filter:
                results.append((eid, int(positions[i])))
        return results

    def query_batch(
        self, query_ids: list[str], window: int = 10,
        kb_filter: set[str] | None = None,
    ) -> dict[str, int]:
        """批量查询：对 query_ids 的每个字符 ID 查 S 段倒排。

        Returns:
            {entry_id → hit_count}。
            优化: 用 Counter 替代 dict[list]，避免逐个 append 的 Python 循环。
        """
        s_start, s_end = SEG_OFFSETS["S"]
        results: dict[str, int] = defaultdict(int)

        for q_pos, qid in enumerate(query_ids):
            if len(qid) < s_end:
                continue
            s_seg = qid[s_start:s_end]
            entry_ids, positions = self._index.get(("S", s_seg), (None, None))
            if entry_ids is None:
                continue

            mask = np.abs(positions - q_pos) <= window
            if not mask.any():
                continue

            matched_eids = entry_ids[mask]
            if kb_filter is not None:
                for eid in matched_eids:
                    if self._entry_kb.get(eid) in kb_filter:
                        results[eid] += 1
            else:
                for eid in matched_eids:
                    results[eid] += 1

        return dict(results)

    @property
    def size(self) -> int:
        return len(self._entry_kb)