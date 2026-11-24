"""T8 精排层测试（方案 §5.6）。

覆盖：DTW 距离、片段提取、三件套剪枝、精排排序。
fastdtw 降级为纯 Python DTW 实现。
"""

from __future__ import annotations
import math

import numpy as np
import pytest

from coordmatch.engine.reranker import (
    dtw_distance, extract_fragment, rerank, RerankResult,
    _euclidean, _cosine,
)


def make_coord(*vals: float) -> np.ndarray:
    """构造坐标向量（补零到 64 维）。"""
    arr = np.zeros(64, dtype=np.float32)
    arr[:len(vals)] = vals
    return arr


@pytest.fixture
def query_coords():
    return [make_coord(1.0, 0.0), make_coord(0.0, 1.0), make_coord(1.0, 1.0)]


@pytest.fixture
def entry_coords_same(query_coords):
    return {"e1": list(query_coords)}


# ── 距离函数 ──────────────────────────────────────────────────────

class TestDistanceFunctions:
    def test_euclidean_same(self):
        a = make_coord(1.0, 2.0)
        assert _euclidean(a, a, 64) == pytest.approx(0.0)

    def test_euclidean_basic(self):
        a = make_coord(0.0)
        b = make_coord(3.0)
        assert _euclidean(a, b, 64) == pytest.approx(3.0)

    def test_euclidean_2d(self):
        a = make_coord(0.0, 0.0)
        b = make_coord(3.0, 4.0)
        assert _euclidean(a, b, 64) == pytest.approx(5.0)

    def test_cosine_same(self):
        a = make_coord(1.0, 2.0)
        assert _cosine(a, a, 64) == pytest.approx(0.0, abs=1e-6)

    def test_cosine_orthogonal(self):
        a = make_coord(1.0, 0.0)
        b = make_coord(0.0, 1.0)
        assert _cosine(a, b, 64) == pytest.approx(1.0)

    def test_dim_limit(self):
        a = np.zeros(64, dtype=np.float32)
        b = np.zeros(64, dtype=np.float32)
        a[0] = 3.0
        b[0] = 0.0
        a[32] = 5.0
        b[32] = 0.0
        assert _euclidean(a, b, 32) == pytest.approx(3.0)


# ── DTW 距离 ──────────────────────────────────────────────────────

class TestDTWDistance:
    def test_identical_sequences(self, query_coords):
        d = dtw_distance(query_coords, query_coords, "euclidean", 30, 64)
        assert d == pytest.approx(0.0, abs=1e-5)

    def test_empty_query(self):
        assert dtw_distance([], [make_coord(1.0)], "euclidean") == float('inf')

    def test_empty_entry(self):
        assert dtw_distance([make_coord(1.0)], [], "euclidean") == float('inf')

    def test_single_element(self):
        a = [make_coord(0.0)]
        b = [make_coord(3.0)]
        d = dtw_distance(a, b, "euclidean", 30, 64)
        assert d == pytest.approx(3.0)

    def test_cosine_identical(self, query_coords):
        d = dtw_distance(query_coords, query_coords, "cosine", 30, 64)
        assert d == pytest.approx(0.0, abs=1e-5)

    def test_window_constraint(self):
        q = [make_coord(float(i)) for i in range(10)]
        e = [make_coord(float(i)) for i in range(10)]
        d = dtw_distance(q, e, "euclidean", window=2, dim=64)
        assert d == pytest.approx(0.0, abs=1e-5)

    def test_shifted_sequence(self):
        q = [make_coord(0.0), make_coord(1.0), make_coord(2.0)]
        e = [make_coord(1.0), make_coord(2.0), make_coord(3.0)]
        d = dtw_distance(q, e, "euclidean", 30, 64)
        assert d > 0


# ── 片段提取 ──────────────────────────────────────────────────────

class TestExtractFragment:
    def test_empty_matched_returns_prefix(self):
        seq = [make_coord(float(i)) for i in range(300)]
        frag = extract_fragment(seq, [])
        assert len(frag) == 200

    def test_empty_seq(self):
        assert extract_fragment([], [0]) == []

    def test_matched_position(self):
        seq = [make_coord(float(i)) for i in range(100)]
        frag = extract_fragment(seq, [50], radius=10, max_windows=3)
        assert len(frag) == 21

    def test_window_merge(self):
        seq = [make_coord(float(i)) for i in range(100)]
        frag = extract_fragment(seq, [10, 12], radius=5, max_windows=3)
        assert len(frag) <= 100

    def test_max_windows_limit(self):
        seq = [make_coord(float(i)) for i in range(1000)]
        frag = extract_fragment(seq, [10, 200, 400, 600, 800], radius=5, max_windows=3)
        assert len(frag) < 1000

    def test_position_at_boundary(self):
        seq = [make_coord(float(i)) for i in range(100)]
        frag = extract_fragment(seq, [0], radius=10, max_windows=3)
        assert len(frag) == 11


# ── 精排主入口 ────────────────────────────────────────────────────

class TestRerank:
    def test_exact_match_top(self, query_coords, entry_coords_same):
        results = rerank(
            query_coords, [("e1", 1.0)], entry_coords_same,
        )
        assert len(results) == 1
        assert results[0].entry_id == "e1"
        assert results[0].distance_primary == pytest.approx(0.0, abs=1e-5)
        assert not results[0].skipped

    def test_top_k(self, query_coords):
        entry_coords = {
            f"e{i}": [make_coord(float(i))] for i in range(5)
        }
        candidates = [(f"e{i}", 1.0) for i in range(5)]
        results = rerank(query_coords, candidates, entry_coords, top_k=3)
        assert len(results) == 3

    def test_skip_ratio_too_short(self, query_coords):
        entry_coords = {"e1": [make_coord(0.0)]}
        long_query = query_coords + [make_coord(0.0)]
        results = rerank(long_query, [("e1", 1.0)], entry_coords)
        assert results[0].skipped

    def test_skip_ratio_too_long(self, query_coords):
        entry_coords = {"e1": [make_coord(0.0)] * 100}
        results = rerank(query_coords, [("e1", 1.0)], entry_coords)
        assert results[0].skipped

    def test_missing_entry_skipped(self, query_coords):
        results = rerank(query_coords, [("missing", 1.0)], {})
        assert results[0].skipped

    def test_sorted_by_distance(self, query_coords):
        entry_coords = {
            "same": list(query_coords),
            "diff": [make_coord(5.0, 5.0)] * 3,
        }
        candidates = [("same", 0.5), ("diff", 0.8)]
        results = rerank(query_coords, candidates, entry_coords)
        assert results[0].entry_id == "same"
        assert results[0].distance_primary < results[1].distance_primary

    def test_cosine_primary(self, query_coords, entry_coords_same):
        results = rerank(
            query_coords, [("e1", 1.0)], entry_coords_same,
            primary="cosine",
        )
        assert results[0].distance_primary == pytest.approx(0.0, abs=1e-5)

    def test_both_distances_computed(self, query_coords, entry_coords_same):
        results = rerank(query_coords, [("e1", 1.0)], entry_coords_same)
        assert results[0].distance_euclidean >= 0
        assert results[0].distance_cosine >= 0

    def test_empty_candidates(self, query_coords):
        results = rerank(query_coords, [], {})
        assert results == []

    def test_matched_positions_used(self, query_coords):
        entry_coords = {"e1": [make_coord(float(i)) for i in range(20)]}
        matched = {"e1": [10]}
        results = rerank(
            query_coords, [("e1", 1.0)], entry_coords,
            entry_matched_pos=matched, fragment_radius=5,
        )
        assert not results[0].skipped