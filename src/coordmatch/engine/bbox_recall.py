"""三维区间投影召回（BBoxIndex）。

架构师指令：采用"三维区间投影"作为召回层的前置粗筛。

v2: 废除全局方差选维，改为查询相关动态选维。
  - 每次查询时计算查询字在192维上的极差（Max-Min）
  - 选极差最大的Top-3维度
  - 强制多样性约束：至少1个G/P/R段维度，至少1个S段维度

段结构（COORD_DIMS）：
  G段: dim 0-7   (字形，8维)
  P段: dim 8-15  (拼音，8维)
  R段: dim 16-31 (部首，16维)
  S段: dim 32-63 (语义，32维 = L1(16)+L2(8)+L3(6)+L4(2))
  L段: dim 64-127 (全零预留)
  C段: dim 128-191 (全零预留)
"""

from __future__ import annotations
import sqlite3

import numpy as np

DEFAULT_MARGIN = 0.005


def get_min_hits(q_len: int) -> int:
    """动态阶梯阈值：短查询严，长查询宽。

    使用 ceil 确保 ratio 不低于设定值（向下取整会导致 ratio 偏低）。

    q_len <= 4:  ceil(q_len * 0.85) — 2字需2字(100%)，3字需3字(100%)，4字需4字(100%)
    q_len <= 10: ceil(q_len * 0.8)  — 5字需4字(80%)，8字需7字(87.5%)，10字需8字(80%)
    q_len > 10:  ceil(q_len * 0.6)  — 11字需7字(64%)，15字需9字(60%)，20字需12字(60%)
    """
    import math
    if q_len <= 4:
        return max(2, math.ceil(q_len * 0.85))
    elif q_len <= 10:
        return max(4, math.ceil(q_len * 0.8))
    else:
        return max(6, math.ceil(q_len * 0.6))

GPR_END = 32
S_START = 32
S_END = 64

SUBSEGMENTS = [
    (0, 8, "G"),
    (8, 16, "P"),
    (16, 32, "R"),
    (32, 48, "L1"),
    (48, 56, "L2"),
    (56, 62, "L3"),
    (62, 64, "L4"),
]


def _get_subseg(dim: int) -> str:
    for lo, hi, name in SUBSEGMENTS:
        if lo <= dim < hi:
            return name
    return "?"


def select_dims_dynamic(
    query_coords: list[np.ndarray], n_dims: int
) -> list[int]:
    """动态极差选维 + 多样性约束 + 子段去冗余（模块级共享函数）。

    1. 计算每个维度上查询字的极差（Max-Min）
    2. 贪心选择极差最大的维度，同时满足：
       a. 段多样性：至少1个G/P/R段(0-31)，至少1个S段(32-63)
       b. 子段去冗余：同一子段最多 max_per_subseg 个维度
    """
    coords = np.array(query_coords)
    ranges = coords.max(axis=0) - coords.min(axis=0)
    sorted_dims = np.argsort(-ranges)

    max_per_subseg = max(2, (n_dims + 3) // 4) if n_dims > 5 else n_dims

    selected = []
    subseg_count: dict[str, int] = {}
    remaining = list(sorted_dims)

    for d in remaining:
        if len(selected) >= n_dims:
            break
        seg = _get_subseg(int(d))
        if subseg_count.get(seg, 0) >= max_per_subseg:
            continue
        selected.append(int(d))
        subseg_count[seg] = subseg_count.get(seg, 0) + 1

    if len(selected) < n_dims:
        for d in remaining:
            if len(selected) >= n_dims:
                break
            if int(d) in selected:
                continue
            selected.append(int(d))

    has_gpr = any(d < GPR_END for d in selected)
    has_s = any(S_START <= d < S_END for d in selected)

    if not has_gpr:
        best_gpr = None
        for d in sorted_dims:
            if d < GPR_END and int(d) not in selected:
                best_gpr = int(d)
                break
        if best_gpr is not None:
            min_range_idx = min(range(len(selected)), key=lambda i: ranges[selected[i]])
            selected[min_range_idx] = best_gpr

    has_s = any(S_START <= d < S_END for d in selected)
    if not has_s:
        best_s = None
        for d in sorted_dims:
            if S_START <= d < S_END and int(d) not in selected:
                best_s = int(d)
                break
        if best_s is not None:
            min_range_idx = min(range(len(selected)), key=lambda i: ranges[selected[i]])
            selected[min_range_idx] = best_s

    return selected


class BBoxIndex:
    """三维区间投影索引。

    支持两种选维模式：
      - "global": 全局方差选维（固定3维，用于对比基准）
      - "dynamic": 查询相关动态极差选维（架构师指令v2）
    """

    def __init__(
        self,
        db_conn: sqlite3.Connection,
        char_coord_map: dict[str, np.ndarray],
        margin: float = DEFAULT_MARGIN,
        dim_selection: str = "dynamic",
        n_dims: int = 3,
        min_hit_ratio: float = 0.5,
        min_hit_strategy: str = "fixed",
    ):
        self.db_conn = db_conn
        self.char_coord_map = char_coord_map
        self.margin = margin
        self.dim_selection = dim_selection
        self.n_dims = n_dims
        self.min_hit_ratio = min_hit_ratio
        self.min_hit_strategy = min_hit_strategy

        self._all_chars = np.array(list(char_coord_map.keys()))
        self._all_coords = np.array([char_coord_map[c] for c in self._all_chars])

        self._char_to_entries: dict[str, set[str]] = {}
        cursor = db_conn.execute("SELECT char, entry_id FROM entry_char_set")
        for char, eid in cursor:
            self._char_to_entries.setdefault(char, set()).add(eid)

        self._eid_to_kb: dict[str, str] = {}
        cursor = db_conn.execute("SELECT entry_id, kb_id FROM kb_entry")
        for eid, kb_id in cursor:
            self._eid_to_kb[eid] = kb_id

        if dim_selection == "global":
            variances = np.var(self._all_coords, axis=0)
            self._fixed_dims = list(np.argsort(-variances)[:n_dims])
        else:
            self._fixed_dims = None

    def _select_dims_dynamic(
        self, query_coords: list[np.ndarray]
    ) -> list[int]:
        """动态极差选维（委托给模块级函数）。"""
        return select_dims_dynamic(query_coords, self.n_dims)

    def query(
        self,
        query_coords: list[np.ndarray],
        allowed_kbs: set[str] | None = None,
        top_n: int = 200,
    ) -> list[tuple[str, float]]:
        """执行三维区间投影召回。

        Args:
            query_coords: 查询词的坐标列表，每个元素是192维ndarray
            allowed_kbs: 允许的知识库ID集合
            top_n: 最大返回候选条目数

        Returns:
            [(entry_id, score), ...] 按命中查询字数降序排列
        """
        if not query_coords:
            return []

        q_len = len(query_coords)

        if self.dim_selection == "dynamic":
            dims = self._select_dims_dynamic(query_coords)
        else:
            dims = self._fixed_dims

        query_proj = np.array(query_coords)[:, dims]
        all_proj = self._all_coords[:, dims]

        entry_hit_count: dict[str, int] = {}
        for i in range(q_len):
            diff = np.abs(all_proj - query_proj[i])
            in_range = np.all(diff <= self.margin, axis=1)
            neighbors = self._all_chars[in_range]

            if len(neighbors) == 0:
                continue

            for c in neighbors:
                for eid in self._char_to_entries.get(str(c), ()):
                    entry_hit_count[eid] = entry_hit_count.get(eid, 0) + 1

        if not entry_hit_count:
            return []

        if self.min_hit_strategy == "dynamic":
            min_hits = get_min_hits(q_len)
        else:
            min_hits = max(1, int(q_len * self.min_hit_ratio))
        results = [
            (eid, count / q_len)
            for eid, count in entry_hit_count.items()
            if count >= min_hits
        ]
        results.sort(key=lambda x: (-x[1], x[0]))

        if allowed_kbs is not None:
            allowed_kbs_set = set(allowed_kbs)
            results = [
                (eid, score)
                for eid, score in results
                if self._eid_to_kb.get(eid) in allowed_kbs_set
            ]

        return results[:top_n]

    def rebuild(self) -> None:
        """重新加载内存倒排索引（index 操作后调用）。"""
        self._char_to_entries.clear()
        cursor = self.db_conn.execute("SELECT char, entry_id FROM entry_char_set")
        for char, eid in cursor:
            self._char_to_entries.setdefault(char, set()).add(eid)

        self._eid_to_kb.clear()
        cursor = self.db_conn.execute("SELECT entry_id, kb_id FROM kb_entry")
        for eid, kb_id in cursor:
            self._eid_to_kb[eid] = kb_id