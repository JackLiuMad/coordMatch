"""相对位置有序 n-gram 签名二次精筛。

在 bbox 召回之后、DTW 精排之前，利用查询字的相对位置 2-gram 签名
快速过滤掉顺序不匹配的候选条目，大幅减少送入 DTW 的候选数。

签名格式：对于查询字序列 [c0, c1, ..., cN-1]，生成 N-1 个 2-gram 签名：
  pos=0: (c0_proj, c1_proj)
  pos=1: (c1_proj, c2_proj)
  ...
  pos=N-2: (cN-2_proj, cN-1_proj)

匹配条件：候选条目中存在两个字，位置差 <= max_pos_delta，
且它们在选定维度上的投影值与签名中对应字的投影值差距 <= margin。
命中签名比例 >= min_match_ratio 才保留。
"""

from __future__ import annotations

import sqlite3

import numpy as np

from .bbox_recall import select_dims_dynamic


class NGramSignatureFilter:
    """相对位置有序 n-gram 签名过滤层。"""

    def __init__(
        self,
        db_conn: sqlite3.Connection,
        char_coord_map: dict[str, np.ndarray],
        margin: float = 0.005,
        min_match_ratio: float = 0.6,
        max_pos_delta: int = 2,
        n_dims: int = 3,
    ):
        self.db_conn = db_conn
        self.char_coord_map = char_coord_map
        self.margin = margin
        self.min_match_ratio = min_match_ratio
        self.max_pos_delta = max_pos_delta
        self.n_dims = n_dims

        self._entry_text: dict[str, str] = {}
        cursor = db_conn.execute("SELECT entry_id, content_text FROM kb_entry")
        for eid, text in cursor:
            self._entry_text[eid] = text

    def rebuild(self) -> None:
        """重新加载条目文本（index 操作后调用）。"""
        self._entry_text.clear()
        cursor = self.db_conn.execute("SELECT entry_id, content_text FROM kb_entry")
        for eid, text in cursor:
            self._entry_text[eid] = text

    def _build_signatures(
        self,
        query_coords: list[np.ndarray],
        dims: list[int],
    ) -> list[tuple[tuple[float, ...], tuple[float, ...], int]]:
        """构建查询的相对位置 2-gram 签名序列。

        Returns:
            [(char1_proj, char2_proj, pos), ...]
            char1_proj / char2_proj 为 tuple[float, ...]，长度 = len(dims)
        """
        q_len = len(query_coords)
        if q_len < 2:
            return []

        query_proj = np.array(query_coords)[:, dims]
        signatures: list[tuple[tuple[float, ...], tuple[float, ...], int]] = []
        for i in range(q_len - 1):
            c1_proj = tuple(float(v) for v in query_proj[i])
            c2_proj = tuple(float(v) for v in query_proj[i + 1])
            signatures.append((c1_proj, c2_proj, i))
        return signatures

    def _match_entry(
        self,
        entry_proj: list[tuple[float, ...] | None],
        signatures: list[tuple[tuple[float, ...], tuple[float, ...], int]],
    ) -> int:
        """检查条目匹配了多少个签名，返回命中数。"""
        L = len(entry_proj)
        margin = self.margin
        max_delta = self.max_pos_delta
        match_count = 0

        for sig_c1, sig_c2, _pos in signatures:
            matched = False
            for j in range(L):
                ej = entry_proj[j]
                if ej is None:
                    continue
                for k in range(j + 1, min(j + 1 + max_delta, L)):
                    ek = entry_proj[k]
                    if ek is None:
                        continue
                    ok = True
                    for d in range(len(sig_c1)):
                        if abs(ej[d] - sig_c1[d]) > margin:
                            ok = False
                            break
                    if not ok:
                        continue
                    for d in range(len(sig_c2)):
                        if abs(ek[d] - sig_c2[d]) > margin:
                            ok = False
                            break
                    if ok:
                        matched = True
                        break
                if matched:
                    break
            if matched:
                match_count += 1

        return match_count

    def filter(
        self,
        candidates: list[tuple[str, float]],
        query_coords: list[np.ndarray],
        dims: list[int] | None = None,
    ) -> list[tuple[str, float]]:
        """对 bbox 候选执行签名过滤。

        Args:
            candidates: bbox 返回的 [(entry_id, score), ...]
            query_coords: 查询词的坐标列表
            dims: 选定维度，None 则自动计算

        Returns:
            过滤后的 [(entry_id, score), ...]
        """
        if not candidates or not query_coords:
            return candidates

        q_len = len(query_coords)
        if q_len < 2:
            return candidates

        if dims is None:
            dims = select_dims_dynamic(query_coords, self.n_dims)

        signatures = self._build_signatures(query_coords, dims)
        if not signatures:
            return candidates

        n_sigs = len(signatures)
        min_match = max(1, int(n_sigs * self.min_match_ratio))

        results: list[tuple[str, float]] = []
        for eid, score in candidates:
            text = self._entry_text.get(eid, "")
            if not text:
                results.append((eid, score))
                continue

            entry_proj: list[tuple[float, ...] | None] = []
            for ch in text:
                coord = self.char_coord_map.get(ch)
                if coord is not None:
                    entry_proj.append(tuple(float(v) for v in coord[dims]))
                else:
                    entry_proj.append(None)

            match_count = self._match_entry(entry_proj, signatures)
            if match_count >= min_match:
                results.append((eid, score))

        return results