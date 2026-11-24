"""OPT-QUAL-004 测试: code 场景路由 BM25。

验证项:
  a. 结构验证: scenario="code" + NullBM25Adapter → 空结果，格式正确
  b. mock BM25: scenario="code" + MockBM25Adapter → 返回 BM25 结果，格式统一
  c. scenario="text" → 路径1 正常工作（回归）
  d. scenario 非法 → ValueError
  e. distance 归一化: distance_primary ∈ [-1, 0]
  f. P99 验证: scenario="code" + MockBM25Adapter（固定延迟）→ P99 < 100ms
"""

from __future__ import annotations
import argparse
import sqlite3
import time
from pathlib import Path

import pytest

from coordmatch.service.cli.cli import cmd_index
from coordmatch.service.api.match import MatchEngine
from coordmatch.service.api.bm25_adapter import NullBM25Adapter
from coordmatch.core.contract import MatchResult, MatchResponse
from coordmatch.engine.permission import UserContext
from coordmatch_data import get_data_dir


class MockBM25Adapter:
    """Mock BM25 适配器（测试用）。

    返回固定的 (entry_id, score) 列表，模拟 BM25 检索。
    可选注入固定延迟用于 P99 验证。
    """

    def __init__(
        self,
        results: list[tuple[str, float]] | None = None,
        delay_ms: float = 0.0,
    ):
        self._results = results or []
        self._delay = delay_ms / 1000.0

    def search(
        self,
        query: str,
        kb_id: str,
        top_k: int,
        user_context: dict,
    ) -> list[tuple[str, float]]:
        if self._delay > 0:
            time.sleep(self._delay)
        return self._results[:top_k]


@pytest.fixture
def indexed_db(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir(exist_ok=True)
    (input_dir / "kb.txt").write_text(
        "语义坐标匹配系统\n"
        "字级语义空间坐标\n"
        "知识库索引建\n"
        "你好世界\n"
        "中文文本规范化\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "index.db"
    args = argparse.Namespace(
        command="index", kb_id="test",
        input=str(input_dir), output_db=str(db_path),
    )
    cmd_index(args)
    return db_path


@pytest.fixture
def engine(indexed_db, tmp_path):
    root = Path(__file__).resolve().parent.parent.parent
    data_dir = get_data_dir()
    conn = sqlite3.connect(str(indexed_db))
    return MatchEngine(data_dir=data_dir, db_conn=conn, kb_id="test")


@pytest.fixture
def engine_with_mock_bm25(indexed_db, tmp_path):
    root = Path(__file__).resolve().parent.parent.parent
    data_dir = get_data_dir()
    conn = sqlite3.connect(str(indexed_db))
    mock = MockBM25Adapter(results=[
        ("test_0", 10.5),
        ("test_1", 8.3),
        ("test_2", 5.0),
    ])
    return MatchEngine(
        data_dir=data_dir, db_conn=conn, kb_id="test",
        bm25_adapter=mock,
    )


class TestScenarioRouting:
    """场景路由测试。"""

    def test_text_scenario_uses_path1(self, engine):
        """scenario='text' 走路径1，返回非空结果。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user, top_k=5, scenario="text")
        assert resp.query_raw == "语义坐标"
        assert isinstance(resp.results, list)

    def test_default_scenario_is_text(self, engine):
        """不传 scenario 默认走路径1。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user, top_k=5)
        assert resp.query_raw == "语义坐标"
        assert isinstance(resp.results, list)

    def test_code_scenario_null_adapter_returns_empty(self, engine):
        """scenario='code' + NullBM25Adapter → 空结果。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("if status == active", user=user, top_k=10, scenario="code")
        assert resp.results == []
        assert resp.total_candidates == 0
        assert resp.query_raw == "if status == active"

    def test_code_scenario_mock_adapter_returns_results(self, engine_with_mock_bm25):
        """scenario='code' + MockBM25Adapter → 返回 BM25 结果。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "if status == active", user=user, top_k=10, scenario="code",
        )
        assert len(resp.results) == 3
        assert resp.results[0].entry_id == "test_0"
        assert resp.results[1].entry_id == "test_1"
        assert resp.results[2].entry_id == "test_2"
        assert resp.total_candidates == 3

    def test_invalid_scenario_raises(self, engine):
        """非法 scenario → ValueError。"""
        user = UserContext(user_id="u1", level="public")
        with pytest.raises(ValueError, match="无效的 scenario"):
            engine.match("test", user=user, scenario="invalid")

    def test_bm25_distance_normalization(self, engine_with_mock_bm25):
        """BM25 distance_primary 归一化到 [-1, 0]。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "test query", user=user, top_k=10, scenario="code",
        )
        for r in resp.results:
            assert -1.0 <= r.distance_primary <= 0.0, \
                f"distance_primary {r.distance_primary} 不在 [-1, 0] 范围"

    def test_bm25_best_result_has_smallest_distance(self, engine_with_mock_bm25):
        """BM25 最高分 → distance 最小（最负）。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "test query", user=user, top_k=10, scenario="code",
        )
        distances = [r.distance_primary for r in resp.results]
        assert distances[0] <= distances[1] <= distances[2]
        assert distances[0] < distances[2]

    def test_bm25_alignment_is_zero(self, engine_with_mock_bm25):
        """BM25 结果的 alignment 为 0（不提供位置信息）。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "test query", user=user, top_k=10, scenario="code",
        )
        for r in resp.results:
            assert r.entry_match_start == 0
            assert r.entry_match_end == 0

    def test_bm25_uncovered_chars_empty(self, engine_with_mock_bm25):
        """BM25 模式下 uncovered_chars 为空。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "test query", user=user, top_k=10, scenario="code",
        )
        assert resp.uncovered_chars == []

    def test_bm25_rank_is_sequential(self, engine_with_mock_bm25):
        """BM25 结果的 rank 从 1 开始递增。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "test query", user=user, top_k=10, scenario="code",
        )
        for i, r in enumerate(resp.results, 1):
            assert r.rank == i

    def test_bm25_top_k_limit(self, engine_with_mock_bm25):
        """BM25 top_k 限制返回数量。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "test query", user=user, top_k=2, scenario="code",
        )
        assert len(resp.results) == 2

    def test_cross_entry_scenario_null_adapter_returns_empty(self, engine):
        """scenario='cross_entry' + NullBM25Adapter → 空结果。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("赔偿", user=user, top_k=10, scenario="cross_entry")
        assert resp.results == []
        assert resp.total_candidates == 0
        assert resp.query_raw == "赔偿"

    def test_cross_entry_scenario_mock_adapter_returns_results(self, engine_with_mock_bm25):
        """scenario='cross_entry' + MockBM25Adapter → 返回 BM25 结果。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "赔偿", user=user, top_k=10, scenario="cross_entry",
        )
        assert len(resp.results) == 3
        assert resp.results[0].entry_id == "test_0"
        assert resp.total_candidates == 3

    def test_cross_entry_distance_normalization(self, engine_with_mock_bm25):
        """cross_entry distance_primary 归一化到 [-1, 0]。"""
        user = UserContext(user_id="u1", level="public")
        resp = engine_with_mock_bm25.match(
            "赔偿", user=user, top_k=10, scenario="cross_entry",
        )
        for r in resp.results:
            assert -1.0 <= r.distance_primary <= 0.0


class TestBM25AdapterProtocol:
    """BM25 适配器接口测试。"""

    def test_null_adapter_returns_empty(self):
        adapter = NullBM25Adapter()
        results = adapter.search("query", "kb1", 10, {})
        assert results == []

    def test_mock_adapter_returns_results(self):
        mock = MockBM25Adapter(results=[("a", 1.0), ("b", 0.5)])
        results = mock.search("query", "kb1", 10, {})
        assert len(results) == 2
        assert results[0] == ("a", 1.0)
        assert results[1] == ("b", 0.5)


class TestBM25P99Performance:
    """BM25 路由 P99 性能验证。"""

    def test_code_scenario_p99_under_100ms(self, indexed_db, tmp_path):
        """scenario='code' + MockBM25Adapter(10ms延迟) → P99 < 100ms。"""
        root = Path(__file__).resolve().parent.parent.parent
        data_dir = get_data_dir()
        conn = sqlite3.connect(str(indexed_db))
        mock = MockBM25Adapter(
            results=[("test_0", 10.0), ("test_1", 5.0)],
            delay_ms=10.0,
        )
        engine = MatchEngine(
            data_dir=data_dir, db_conn=conn, kb_id="test",
            bm25_adapter=mock,
        )
        user = UserContext(user_id="u1", level="public")

        latencies = []
        for _ in range(50):
            t0 = time.perf_counter()
            engine.match("if status == active", user=user, top_k=10, scenario="code")
            latencies.append((time.perf_counter() - t0) * 1000)

        latencies.sort()
        p99 = latencies[max(0, int(len(latencies) * 0.99) - 1)]
        assert p99 < 100.0, f"P99={p99:.1f}ms 超标"
    def test_cross_entry_scenario_p99_under_100ms(self, indexed_db, tmp_path):
        """scenario='cross_entry' + MockBM25Adapter(10ms延迟) → P99 < 100ms。"""
        root = Path(__file__).resolve().parent.parent.parent
        data_dir = get_data_dir()
        conn = sqlite3.connect(str(indexed_db))
        mock = MockBM25Adapter(
            results=[("test_0", 10.0), ("test_1", 5.0)],
            delay_ms=10.0,
        )
        engine = MatchEngine(
            data_dir=data_dir, db_conn=conn, kb_id="test",
            bm25_adapter=mock,
        )
        user = UserContext(user_id="u1", level="public")

        latencies = []
        for _ in range(50):
            t0 = time.perf_counter()
            engine.match("赔偿", user=user, top_k=10, scenario="cross_entry")
            latencies.append((time.perf_counter() - t0) * 1000)

        latencies.sort()
        p99 = latencies[max(0, int(len(latencies) * 0.99) - 1)]
        assert p99 < 100.0, f"P99={p99:.1f}ms 超标"