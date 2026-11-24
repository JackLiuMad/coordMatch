"""L1.matcher.rerank: 精排层（T8）。

纯欧氏 DTW 精排（fastdtw 降级为纯 Python 实现）。

按方案 §5.6：
  1. 三件套剪枝：N_q/N_e > 3 或 N_e/N_q > 10 跳过
  2. 片段化策略：matched_positions ±radius 字，最多 max_windows 窗口
  3. DTW 距离：纯欧氏（权重已在坐标生成时用一次）
  4. 排序按 primary_metric 升序（距离越小越相似）
"""

from __future__ import annotations
import math

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


@njit(cache=True)
def _subseq_dtw_banded_numba(
    q_arr: np.ndarray, e_arr: np.ndarray,
    m: int, n: int, dim: int,
    early_stop_threshold: float, window: int,
) -> tuple[float, int, int]:
    """numba 加速的子序列 DTW + 动态滑动 Band（纯标量循环）。

    纯标量实现，避免 numpy 调度开销，numba 编译后为机器码。
    """
    prev = np.zeros(m + 1, dtype=np.float64)
    prev_start = np.zeros(m + 1, dtype=np.int32)
    for j in range(m + 1):
        prev_start[j] = j

    j_min_prev = 1

    for i in range(1, n + 1):
        j_start = i if i > j_min_prev else j_min_prev
        j_end = j_start + window
        if j_end > m:
            j_end = m

        if j_start > j_end:
            return float('inf'), 0, 0

        curr = np.full(m + 1, float('inf'), dtype=np.float64)
        curr_start = np.zeros(m + 1, dtype=np.int32)

        running_min = float('inf')
        running_min_start = 0
        new_j_min_prev = j_start

        for j in range(j_start, j_end + 1):
            d = 0.0
            for d_idx in range(dim):
                diff = e_arr[j - 1, d_idx] - q_arr[i - 1, d_idx]
                d += diff * diff
            d = math.sqrt(d)

            match_cost = prev[j - 1] + d

            if j > j_start:
                if curr[j - 1] < match_cost:
                    curr[j] = curr[j - 1]
                    curr_start[j] = curr_start[j - 1]
                else:
                    curr[j] = match_cost
                    curr_start[j] = prev_start[j - 1]
            else:
                curr[j] = match_cost
                curr_start[j] = prev_start[j - 1]

            if curr[j] < running_min:
                running_min = curr[j]
                running_min_start = curr_start[j]
                new_j_min_prev = j

        j_min_prev = new_j_min_prev

        prev = curr
        prev_start = curr_start

        if running_min > early_stop_threshold:
            return float('inf'), 0, 0

    best_j = 1
    best_dist = prev[1]
    for j in range(2, m + 1):
        if prev[j] < best_dist:
            best_dist = prev[j]
            best_j = j

    best_start = prev_start[best_j]
    best_end = best_j - 1

    return best_dist, best_start, best_end


@dataclass(frozen=True)
class RerankResult:
    """精排结果。"""
    entry_id: str
    distance_primary: float
    distance_cosine: float
    distance_euclidean: float
    entry_match_start: int = 0
    entry_match_end: int = 0
    skipped: bool = False


def _euclidean(a: np.ndarray, b: np.ndarray, dim: int) -> float:
    """欧氏距离（前 dim 维）。"""
    diff = a[:dim] - b[:dim]
    return float(math.sqrt(float(diff @ diff)))


def _cosine(a: np.ndarray, b: np.ndarray, dim: int) -> float:
    """余弦距离（1 - cosine similarity，前 dim 维）。"""
    ad, bd = a[:dim], b[:dim]
    na = float(math.sqrt(float(ad @ ad)))
    nb = float(math.sqrt(float(bd @ bd)))
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    return 1.0 - float(ad @ bd) / (na * nb)


def dtw_distance(
    q: list[np.ndarray], e: list[np.ndarray],
    dist: str = "euclidean", window: int = 30, dim: int = 64,
) -> float:
    """纯 Python DTW 距离（Sakoe-Chiba band 约束，距离按行计算）。

    复杂度 O(len(q) × 2 × window)，距离按行计算避免三维数组。
    DP 用 numpy array 替代 Python list。
    """
    n, m = len(q), len(e)
    if n == 0 or m == 0:
        return float('inf')

    w = max(window, abs(n - m))

    q_arr = np.stack([x[:dim] for x in q]).astype(np.float64)
    e_arr = np.stack([x[:dim] for x in e]).astype(np.float64)

    prev = np.full(m + 1, float('inf'), dtype=np.float64)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr = np.full(m + 1, float('inf'), dtype=np.float64)

        j_start = max(1, i - w)
        j_end = min(m, i + w)

        # 按行计算距离（避免三维数组）
        if dist == "euclidean":
            diff = e_arr[j_start - 1:j_end] - q_arr[i - 1]
            row_dist = np.sqrt(np.sum(diff * diff, axis=1))
        else:
            q_norm_i = np.linalg.norm(q_arr[i - 1])
            e_slice = e_arr[j_start - 1:j_end]
            e_norms = np.linalg.norm(e_slice, axis=1)
            denom = q_norm_i * e_norms + 1e-12
            cos_sim = (e_slice @ q_arr[i - 1]) / denom
            row_dist = 1.0 - cos_sim

        for jj, j in enumerate(range(j_start, j_end + 1)):
            d = float(row_dist[jj])
            curr[j] = d + min(prev[j], curr[j - 1], prev[j - 1])

        prev = curr

    return float(prev[m])


def subsequence_dtw_distance(
    q: list[np.ndarray], e: list[np.ndarray],
    dist: str = "euclidean", dim: int = 64,
    early_stop_threshold: float = float('inf'),
    _q_arr: np.ndarray | None = None,
    _e_arr: np.ndarray | None = None,
    window: int | None = None,
) -> tuple[float, int, int]:
    """子序列 DTW 距离（条目字符免费跳过，查询必须完全消费）。

    D[0][j] = 0          (空查询匹配任何条目前缀)
    D[i][0] = INF        (非空查询不能匹配空条目)
    D[i][j] = min(D[i-1][j-1] + dist(q[i-1], e[j-1]), D[i][j-1])
    最终距离 = min_j D[Nq][j]

    内层循环向量化: curr[1:] = np.minimum.accumulate(match_costs)。
    距离按行计算，不预分配 Nq×Ne×dim 三维数组。
    提前终止: 当某行最小值 > early_stop_threshold 时返回 INF。
    动态滑动 Band: 每行从上一行最小值位置开始，宽度 window。

    Returns:
        (距离, entry_match_start, entry_match_end)  # 0-indexed, inclusive
    """
    n, m = len(q), len(e)
    if n == 0 or m == 0:
        return float('inf'), 0, 0

    if _q_arr is not None:
        q_arr = _q_arr
    else:
        q_arr = np.stack([x[:dim] for x in q]).astype(np.float64)
    if _e_arr is not None:
        e_arr = _e_arr
    else:
        e_arr = np.stack([x[:dim] for x in e]).astype(np.float64)

    if window is not None and window < m:
        return _subseq_dtw_banded(
            q_arr, e_arr, dist, m, n,
            early_stop_threshold, window,
        )

    prev = np.zeros(m + 1, dtype=np.float64)
    curr = np.empty(m + 1, dtype=np.float64)

    diff_buf = np.empty((m, dim), dtype=np.float64) if dist == "euclidean" else None
    row_dist_buf = np.empty(m, dtype=np.float64)
    match_costs_buf = np.empty(m, dtype=np.float64)
    prefix_min_buf = np.empty(m, dtype=np.float64)
    path_matrix = np.empty((n, m), dtype=np.bool_)
    path_matrix[:, 0] = True

    for i in range(1, n + 1):
        if dist == "euclidean":
            np.subtract(e_arr, q_arr[i - 1], out=diff_buf)
            np.square(diff_buf, out=diff_buf)
            np.sum(diff_buf, axis=1, out=row_dist_buf)
            np.sqrt(row_dist_buf, out=row_dist_buf)
        else:
            q_norm_i = np.linalg.norm(q_arr[i - 1])
            e_norms = np.linalg.norm(e_arr, axis=1)
            denom = q_norm_i * e_norms + 1e-12
            cos_sim = (e_arr @ q_arr[i - 1]) / denom
            np.subtract(1.0, cos_sim, out=row_dist_buf)

        np.add(prev[:m], row_dist_buf, out=match_costs_buf)

        curr[0] = float('inf')

        np.minimum.accumulate(match_costs_buf, out=prefix_min_buf)
        curr[1:] = prefix_min_buf

        np.less_equal(match_costs_buf[1:], prefix_min_buf[:-1], out=path_matrix[i - 1, 1:])

        prev, curr = curr, prev

        if prefix_min_buf[-1] > early_stop_threshold:
            return float('inf'), 0, 0

    best_j = int(np.argmin(prev[1:])) + 1
    best_dist = float(prev[best_j])

    i_track, j_track = n, best_j
    while i_track > 0 and j_track > 0:
        if path_matrix[i_track - 1, j_track - 1]:
            i_track -= 1
            j_track -= 1
        else:
            j_track -= 1
    best_start = j_track
    best_end = best_j - 1

    return best_dist, best_start, best_end


def _subseq_dtw_banded(
    q_arr: np.ndarray, e_arr: np.ndarray,
    dist: str, m: int, n: int,
    early_stop_threshold: float, window: int,
) -> tuple[float, int, int]:
    """子序列 DTW + 动态滑动 Band。

    优先使用 numba 加速版本（纯标量循环，编译为机器码）。
    numba 不可用时回退到 numpy 向量化版本。
    """
    if _NUMBA_AVAILABLE and dist == "euclidean":
        dim = q_arr.shape[1]
        return _subseq_dtw_banded_numba(
            q_arr, e_arr, m, n, dim, early_stop_threshold, window,
        )

    prev = np.zeros(m + 1, dtype=np.float64)
    prev_start = np.arange(m + 1, dtype=np.int32)
    j_min_prev = 1

    for i in range(1, n + 1):
        j_start = max(i, j_min_prev)
        j_end = min(j_start + window, m)

        if j_start > j_end:
            return float('inf'), 0, 0

        if dist == "euclidean":
            diff = e_arr[j_start - 1:j_end] - q_arr[i - 1]
            row_dist = np.sqrt(np.sum(diff * diff, axis=1))
        else:
            q_norm_i = np.linalg.norm(q_arr[i - 1])
            e_slice = e_arr[j_start - 1:j_end]
            e_norms = np.linalg.norm(e_slice, axis=1)
            denom = q_norm_i * e_norms + 1e-12
            cos_sim = (e_slice @ q_arr[i - 1]) / denom
            row_dist = 1.0 - cos_sim

        match_costs = prev[j_start - 1:j_end] + row_dist
        match_starts = prev_start[j_start - 1:j_end]

        curr = np.full(m + 1, float('inf'), dtype=np.float64)
        curr_start = np.full(m + 1, 0, dtype=np.int32)
        curr[0] = float('inf')
        curr_start[0] = 0

        prefix_min = np.minimum.accumulate(match_costs)
        curr[j_start:j_end + 1] = prefix_min

        is_new_min = match_costs == prefix_min
        temp_starts = np.where(is_new_min, match_starts, -1)
        curr_start[j_start:j_end + 1] = np.maximum.accumulate(temp_starts)

        j_min_prev = j_start + int(np.argmin(prefix_min))

        prev = curr
        prev_start = curr_start

        if prefix_min.min() > early_stop_threshold:
            return float('inf'), 0, 0

    best_j = int(np.argmin(prev[1:])) + 1
    best_dist = float(prev[best_j])
    best_start = int(prev_start[best_j])
    best_end = best_j - 1

    return best_dist, best_start, best_end


def extract_fragment(
    coord_seq: list[np.ndarray],
    matched_positions: list[int],
    radius: int = 100, max_windows: int = 3,
) -> list[np.ndarray]:
    """片段提取（方案 §5.6.1）。

    matched_positions 为空 → 用条目前 200 字。
    非空 → 每命中位置 ±radius 字，合并窗口。
    窗口数 ≤ max_windows，超过取命中密度最高的。
    """
    n = len(coord_seq)
    if n == 0:
        return []

    if not matched_positions:
        return coord_seq[:200]

    windows: list[tuple[int, int, int]] = []
    for pos in sorted(set(matched_positions)):
        start = max(0, pos - radius)
        end = min(n, pos + radius + 1)
        merged = False
        for i, (ws, we, wc) in enumerate(windows):
            if start <= we:
                windows[i] = (ws, max(we, end), wc + 1)
                merged = True
                break
        if not merged:
            windows.append((start, end, 1))

    if len(windows) > max_windows:
        windows.sort(key=lambda x: x[2], reverse=True)
        windows = windows[:max_windows]
    windows.sort(key=lambda x: x[0])

    fragment: list[np.ndarray] = []
    for start, end, _ in windows:
        fragment.extend(coord_seq[start:end])
    return fragment


def _coarse_euclidean(
    query_coords: list[np.ndarray],
    fragment: list[np.ndarray],
    dim: int,
) -> float:
    """粗排欧氏距离（矩阵乘法替代三维数组，逐字最小距离的平方和）。"""
    if not query_coords or not fragment:
        return float('inf')
    q_arr = np.stack([x[:dim] for x in query_coords]).astype(np.float64)
    f_arr = np.stack([x[:dim] for x in fragment]).astype(np.float64)
    q_sq = np.sum(q_arr * q_arr, axis=1)
    f_sq = np.sum(f_arr * f_arr, axis=1)
    cross = q_arr @ f_arr.T
    dists = q_sq[:, None] + f_sq[None, :] - 2.0 * cross
    np.maximum(dists, 0.0, out=dists)
    return float(np.min(dists, axis=1).sum())


def rerank(
    query_coords: list[np.ndarray],
    candidates: list[tuple[str, float]],
    entry_coords: dict[str, list[np.ndarray]],
    entry_matched_pos: dict[str, list[int]] | None = None,
    primary: str = "euclidean",
    active_dims: int = 64,
    top_k: int = 10,
    dtw_window: int = 15,
    fragment_radius: int = 100,
    max_windows: int = 3,
    enable_coarse_filter: bool = True,
    coarse_top_n: int = 50,
    compute_cosine: bool = False,
    dtw_mode: str = "subsequence",
) -> list[RerankResult]:
    """精排主入口（方案 §5.6.2 + 兜底2）。

    兜底2（enable_coarse_filter=True）：
      1. 对所有候选用粗排欧氏距离排序，取 Top-{coarse_top_n}
      2. 对 Top-{coarse_top_n} 跑 DTW 精排
    若 enable_coarse_filter=False，对所有候选直接跑 DTW。

    Args:
        query_coords: 查询的坐标序列（每字一个 np.ndarray）。
        candidates: 召回候选 [(entry_id, fused_score), ...]。
        entry_coords: {entry_id → 坐标序列}。
        entry_matched_pos: {entry_id → matched_positions}。
        primary: 主距离度量（"euclidean" 或 "cosine"）。
        active_dims: 参与距离计算的维度数。
        top_k: 返回前 K 个结果。
        enable_coarse_filter: 是否启用兜底2（欧氏粗排）。
        coarse_top_n: 粗排后保留的候选数。
        dtw_mode: "subsequence"（默认，子序列 DTW）、"standard"（标准 DTW，fallback）。

    Returns:
        按 distance_primary 升序排列的精排结果。
    """
    if entry_matched_pos is None:
        entry_matched_pos = {}

    n_q = len(query_coords)

    if n_q == 0 or len(candidates) == 0:
        return []

    q_arr = np.stack([x[:active_dims] for x in query_coords]).astype(np.float64)
    q_sq = np.sum(q_arr * q_arr, axis=1)

    frag_cache: dict[str, list[np.ndarray] | None] = {}
    e_arr_cache: dict[str, np.ndarray] = {}
    e_sq_cache: dict[str, np.ndarray] = {}

    def _get_fragment(entry_id: str) -> list[np.ndarray] | None:
        if entry_id in frag_cache:
            return frag_cache[entry_id]
        coord_seq = entry_coords.get(entry_id)
        if coord_seq is None or len(coord_seq) == 0:
            frag_cache[entry_id] = None
            return None
        n_e = len(coord_seq)
        if n_q / n_e > 3 or n_e / n_q > 12:
            frag_cache[entry_id] = None
            return None
        matched_pos = entry_matched_pos.get(entry_id, [])
        frag = extract_fragment(coord_seq, matched_pos, fragment_radius, max_windows)
        frag = frag if frag else None
        frag_cache[entry_id] = frag
        if frag is not None:
            e_arr = np.stack(
                [x[:active_dims] for x in frag]
            ).astype(np.float64)
            e_arr_cache[entry_id] = e_arr
            e_sq_cache[entry_id] = np.sum(e_arr * e_arr, axis=1)
        return frag

    if enable_coarse_filter and len(candidates) > coarse_top_n:
        coarse_scores: list[tuple[str, float]] = []
        for entry_id, _ in candidates:
            frag = _get_fragment(entry_id)
            if frag is None:
                coarse_scores.append((entry_id, float('inf')))
            else:
                f_arr = e_arr_cache[entry_id]
                f_sq = e_sq_cache[entry_id]
                cross = q_arr @ f_arr.T
                dists = q_sq[:, None] + f_sq[None, :] - 2.0 * cross
                np.maximum(dists, 0.0, out=dists)
                d = float(np.min(dists, axis=1).sum())
                coarse_scores.append((entry_id, d))
        coarse_scores.sort(key=lambda x: x[1])
        dtw_candidates = [
            (eid, 0.0) for eid, _ in coarse_scores[:coarse_top_n]
        ]
    else:
        dtw_candidates = candidates

    results: list[RerankResult] = []
    top_k_threshold = float('inf')
    valid_count = 0

    use_subseq_global = dtw_mode == "subsequence"


    for entry_id, _ in dtw_candidates:
        frag = _get_fragment(entry_id)
        if frag is None:
            results.append(RerankResult(
                entry_id, float('inf'), float('inf'), float('inf'),
                skipped=True,
            ))
            continue

        n_e = len(frag)
        e_arr = e_arr_cache[entry_id]
        if use_subseq_global:
            d_euc, match_start, match_end = subsequence_dtw_distance(
                query_coords, frag, "euclidean", active_dims,
                early_stop_threshold=top_k_threshold,
                _q_arr=q_arr,
                _e_arr=e_arr,
                window=dtw_window,
            )
        else:
            d_euc = dtw_distance(
                query_coords, frag, "euclidean", dtw_window, active_dims,
            )
            match_start, match_end = 0, n_e - 1

        if compute_cosine:
            if use_subseq_global:
                d_cos, _, _ = subsequence_dtw_distance(
                    query_coords, frag, "cosine", active_dims,
                    _q_arr=q_arr,
                    _e_arr=e_arr,
                )
            else:
                d_cos = dtw_distance(
                    query_coords, frag, "cosine", dtw_window, active_dims,
                )
        else:
            d_cos = 0.0

        d_primary = d_euc if primary == "euclidean" else d_cos
        results.append(RerankResult(
            entry_id, d_primary, d_cos, d_euc,
            entry_match_start=match_start,
            entry_match_end=match_end,
            skipped=False,
        ))
        valid_count += 1

        if valid_count >= top_k:
            valid = [r for r in results if not r.skipped]
            valid_sorted = sorted(valid, key=lambda r: r.distance_primary)
            top_k_threshold = valid_sorted[top_k - 1].distance_primary

    results.sort(key=lambda r: r.distance_primary)
    return results[:top_k]