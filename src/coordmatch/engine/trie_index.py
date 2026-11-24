"""L1.matcher.trie_index: Trie 前缀索引（T7 召回路 1）。

从 kb_entry 的 id_sequence 构建 S 段前缀 → entry_id 映射，
支持按 S 段前缀快速召回候选条目。
"""

from __future__ import annotations
from collections import defaultdict
from coordmatch.core.contract import SEG_OFFSETS


class TrieIndex:
    """S 段前缀索引。

    内部用 dict[S段 → set[entry_id]] 实现（S 段固定 6 字符，无需真正 Trie 树）。
    支持前缀搜索：给定 S 段前缀，返回所有匹配的 entry_id。
    """

    def __init__(self):
        self._index: dict[str, set[str]] = defaultdict(set)
        self._entry_kb: dict[str, str] = {}
        self._s_start, self._s_end = SEG_OFFSETS["S"]

    def add_entry(self, entry_id: str, kb_id: str, id_sequence: list[str]) -> None:
        """添加条目：对 id_sequence 中每个字符 ID 提取 S 段，建立映射。"""
        self._entry_kb[entry_id] = kb_id
        for cid in id_sequence:
            if len(cid) >= self._s_end:
                s_seg = cid[self._s_start:self._s_end]
                self._index[s_seg].add(entry_id)

    def build_from_entries(
        self, entries: list[tuple[str, str, list[str]]],
    ) -> None:
        """批量构建：entries = [(entry_id, kb_id, id_sequence), ...]。"""
        self._index = defaultdict(set)
        self._entry_kb = {}
        for entry_id, kb_id, id_seq in entries:
            self.add_entry(entry_id, kb_id, id_seq)

    def search(
        self, s_prefix: str, top_n: int = 200,
        kb_filter: set[str] | None = None,
    ) -> list[str]:
        """按 S 段前缀搜索，返回匹配的 entry_id 列表（至多 top_n）。"""
        matched = self._index.get(s_prefix, set())
        if kb_filter is not None:
            matched = {eid for eid in matched if self._entry_kb.get(eid) in kb_filter}
        return list(matched)[:top_n]

    def search_by_ids(
        self, query_ids: list[str], top_n: int = 200,
        kb_filter: set[str] | None = None,
    ) -> list[str]:
        """对查询的每个字符 ID 提取 S 段，合并搜索结果。"""
        result_set: set[str] = set()
        for qid in query_ids:
            if len(qid) >= self._s_end:
                s_seg = qid[self._s_start:self._s_end]
                result_set.update(self.search(s_seg, top_n, kb_filter))
        return list(result_set)[:top_n]

    @property
    def size(self) -> int:
        return len(self._entry_kb)