"""L1.matcher.bloom_index: n-gram 布隆过滤器（T7 召回路 3/4）。

对每个条目的 id_sequence 计算 n-gram 布隆位图（1024 bit = 32 × uint32）。
查询时计算查询位图与条目位图的 AND 命中比例，比例 >= 阈值则召回。

按方案 §5.5.2：
  - extract_sgr(id) = G段 + R段 + S段（跳过 P 段，P 段多音字不稳定）
  - 3 个 hash 函数，1024 bit
  - 位置分桶（pos_bucket_size=10）
"""

from __future__ import annotations
import hashlib
import heapq

import numpy as np
from coordmatch.core.contract import SEG_OFFSETS


def extract_sgr(coord_id: str) -> str:
    """从字符 ID 提取 S+G+R 段（跳过 P 段）。"""
    g_start, g_end = SEG_OFFSETS["G"]
    r_start, r_end = SEG_OFFSETS["R"]
    s_start, s_end = SEG_OFFSETS["S"]
    return coord_id[g_start:g_end] + coord_id[r_start:r_end] + coord_id[s_start:s_end]


def _hash_k(s: str, k: int) -> int:
    """第 k 个 hash 函数 → [0, 1024)。"""
    h = hashlib.md5(f"{k}:{s}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % 1024


def compute_ngram_bloom(
    id_sequence: list[str], n: int, pos_bucket_size: int = 10,
) -> np.ndarray:
    """计算 n-gram 布隆位图（1024 bit，返回 32 个 uint32）。"""
    bits = np.zeros(1024, dtype=np.uint8)
    if len(id_sequence) < n:
        return np.packbits(bits.reshape(32, 32), axis=1).view(np.uint32).flatten()

    for i in range(len(id_sequence) - n + 1):
        ngram = "|".join(
            extract_sgr(id_sequence[i + j]) for j in range(n)
        )
        bucket = i // pos_bucket_size
        hash_input = f"{ngram}:{bucket}"
        for k in range(3):
            bits[_hash_k(hash_input, k)] = 1

    packed = np.packbits(bits.reshape(32, 32), axis=1)
    packed = np.ascontiguousarray(packed)
    return packed.view(np.uint32).flatten()


class BloomIndex:
    """n-gram 布隆过滤器索引。"""

    def __init__(self):
        self.entry_ids: list[str] = []
        self.entry_kb_id: list[str] = []
        self.entry_s_first_char: list[str] = []
        self._s_first_ords: np.ndarray | None = None
        self._s_prefix2_codes: np.ndarray | None = None
        self.n2_blooms: np.ndarray | None = None
        self.n3_blooms: np.ndarray | None = None
        self._s_start, self._s_end = SEG_OFFSETS["S"]

    def _extract_s_prefix2(self, id_sequence: list[str]) -> int:
        """提取条目首字的 S 段前 3 字符编码（用于严格预筛）。"""
        if not id_sequence:
            return 0
        cid = id_sequence[0]
        if len(cid) >= self._s_start + 3:
            return (ord(cid[self._s_start]) * 65536 +
                    ord(cid[self._s_start + 1])) * 65536 + ord(cid[self._s_start + 2])
        return 0

    def build_from_entries(
        self, entries: list[tuple[str, str, list[str]]],
    ) -> None:
        """批量构建：entries = [(entry_id, kb_id, id_sequence), ...]。"""
        n_blooms = len(entries)
        self.entry_ids = [e[0] for e in entries]
        self.entry_kb_id = [e[1] for e in entries]
        self.entry_s_first_char = [
            self._extract_s_first(e[2]) for e in entries
        ]
        self._s_first_ords = np.array(
            [ord(c) for c in self.entry_s_first_char], dtype=np.int32,
        )
        self._s_prefix2_codes = np.array(
            [self._extract_s_prefix2(e[2]) for e in entries], dtype=np.int64,
        )
        self.n2_blooms = np.zeros((n_blooms, 32), dtype=np.uint32)
        self.n3_blooms = np.zeros((n_blooms, 32), dtype=np.uint32)
        for i, (_, _, id_seq) in enumerate(entries):
            self.n2_blooms[i] = compute_ngram_bloom(id_seq, 2)
            self.n3_blooms[i] = compute_ngram_bloom(id_seq, 3)

    def _extract_s_first(self, id_sequence: list[str]) -> str:
        """提取条目首字的 S 段首字符（用于预筛）。"""
        if not id_sequence:
            return ""
        cid = id_sequence[0]
        if len(cid) >= self._s_end:
            return cid[self._s_start]
        return ""

    def query(
        self, query_ids: list[str], n: int, top_n: int = 200,
        kb_filter: set[str] | None = None,
        threshold: float = 0.55,
    ) -> list[tuple[str, float]]:
        """查询 n-gram 布隆，返回 [(entry_id, hit_ratio), ...]。

        含 3 偏移查询（offset ∈ {0, 5, 10}），取最大命中比例。
        threshold 默认 0.55（从 0.60 下调，增加召回候选数）。
        """
        if self.n2_blooms is None or len(self.entry_ids) == 0:
            return []

        blooms = self.n2_blooms if n == 2 else self.n3_blooms
        query_s_first_chars = set()
        for qid in query_ids:
            if len(qid) >= self._s_end:
                query_s_first_chars.add(qid[self._s_start])

        if not query_s_first_chars or self._s_first_ords is None:
            return []

        query_prefix2_codes = set()
        for qid in query_ids:
            if len(qid) >= self._s_start + 3:
                code = (ord(qid[self._s_start]) * 65536 +
                        ord(qid[self._s_start + 1])) * 65536 + ord(qid[self._s_start + 2])
                query_prefix2_codes.add(code)
        if not query_prefix2_codes or self._s_prefix2_codes is None:
            return []

        query_p2 = np.array(list(query_prefix2_codes), dtype=np.int64)
        mask = np.isin(self._s_prefix2_codes, query_p2)
        candidate_mask = np.where(mask)[0]
        if kb_filter is not None:
            candidate_mask = np.array(
                [i for i in candidate_mask if self.entry_kb_id[i] in kb_filter],
                dtype=np.int64,
            )
        if len(candidate_mask) == 0:
            return []

        candidates: dict[str, float] = {}
        target_blooms = blooms[candidate_mask]
        for offset in (0, 5, 10):
            shifted_ids = self._shift_positions(query_ids, offset)
            shifted_bits = compute_ngram_bloom(shifted_ids, n)
            query_bit_count = int(np.bitwise_count(shifted_bits).sum())

            and_result = np.bitwise_and(
                shifted_bits[None, :], target_blooms,
            )
            hit_counts = np.bitwise_count(and_result).sum(axis=1)
            if query_bit_count > 0:
                hit_ratios = hit_counts / query_bit_count
            else:
                hit_ratios = np.zeros_like(hit_counts, dtype=float)

            for j in np.where(hit_ratios >= threshold)[0]:
                idx = int(candidate_mask[j])
                entry_id = self.entry_ids[idx]
                ratio = float(hit_ratios[j])
                if entry_id not in candidates or ratio > candidates[entry_id]:
                    candidates[entry_id] = ratio

        return heapq.nlargest(top_n, candidates.items(), key=lambda x: x[1])

    @staticmethod
    def _shift_positions(query_ids: list[str], offset: int) -> list[str]:
        """位置偏移：在查询前补 offset 个占位 ID。"""
        placeholder = "??" * 10 + "?"
        return [placeholder] * offset + query_ids

    @property
    def size(self) -> int:
        return len(self.entry_ids)