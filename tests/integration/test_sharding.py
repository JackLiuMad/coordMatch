"""分片引擎集成测试：ShardEngine + MultiShardEngine。

验证：
1. ShardEngine 单分片查询
2. MultiShardEngine 多分片并发查询
3. ID 隔离（kb_id:shard_id:entry_id）
4. Score 融合（跨分片结果合并）
5. MatchResult 含 kb_id / shard_id 字段
6. 线程安全（并发查询不崩溃）
"""

from __future__ import annotations
import argparse
import sqlite3
from pathlib import Path

import pytest

from coordmatch.service.cli.cli import cmd_index
from coordmatch.core.config import get_data_dir
from coordmatch.sharding import ShardEngine, MultiShardEngine


def _build_shard(
    tmp_path: Path, shard_id: str, kb_id: str, texts: list[str],
) -> Path:
    """用 cmd_index 构建一个分片 DB。"""
    input_dir = tmp_path / f"input_{shard_id}"
    input_dir.mkdir(exist_ok=True)
    for i, text in enumerate(texts):
        (input_dir / f"doc_{i}.txt").write_text(text, encoding="utf-8")

    db_path = tmp_path / f"{shard_id}.db"
    args = argparse.Namespace(
        command="index",
        kb_id=kb_id,
        input=str(input_dir),
        output_db=str(db_path),
    )
    cmd_index(args)
    return db_path


@pytest.fixture
def data_dir() -> Path:
    return get_data_dir()


@pytest.fixture
def two_shards(tmp_path):
    """构建两个分片：民法典条目 + 合同法条目。"""
    shard1 = _build_shard(
        tmp_path, "shard_0001", "kb-civil-law",
        [
            "民事主体的人身权利财产权利以及其他合法权益受法律保护",
            "民事主体按照自己的意愿依法设立法人组织",
            "法人应当有自己的名称组织机构住所",
        ],
    )
    shard2 = _build_shard(
        tmp_path, "shard_0002", "kb-civil-law",
        [
            "当事人应当按照约定全面履行自己的义务",
            "当事人一方不履行合同义务或者履行合同义务不符合约定的应当承担违约责任",
            "违约金过高时可以请求适当减少",
        ],
    )
    return shard1, shard2


@pytest.fixture
def three_shards(tmp_path):
    """构建三个分片，分属两个知识库。"""
    shard1 = _build_shard(
        tmp_path, "shard_0001", "kb-civil-law",
        ["民事主体的人身权利财产权利受法律保护"],
    )
    shard2 = _build_shard(
        tmp_path, "shard_0002", "kb-civil-law",
        ["当事人不履行合同义务应当承担违约责任"],
    )
    shard3 = _build_shard(
        tmp_path, "shard_0003", "kb-criminal-law",
        ["犯罪分子应当受到刑罚处罚"],
    )
    return shard1, shard2, shard3


# ── ShardEngine 单分片测试 ──────────────────────────────────────

class TestShardEngine:
    def test_init_and_entry_count(self, two_shards, data_dir):
        shard1, _ = two_shards
        engine = ShardEngine(
            db_path=shard1, shard_id="shard_0001",
            kb_id="kb-civil-law", data_dir=data_dir,
        )
        assert engine.entry_count == 3
        engine.close()

    def test_recall_returns_candidates(self, two_shards, data_dir):
        shard1, _ = two_shards
        engine = ShardEngine(
            db_path=shard1, shard_id="shard_0001",
            kb_id="kb-civil-law", data_dir=data_dir,
        )
        norm_text = "民事主体的人身权利"
        query_ids, query_coords, uncovered = engine.encode_query(norm_text)
        assert len(query_ids) > 0
        fused, matched_pos = engine.recall(query_ids, top_n=10)
        assert len(fused) > 0
        engine.close()

    def test_load_entry_coords(self, two_shards, data_dir):
        shard1, _ = two_shards
        engine = ShardEngine(
            db_path=shard1, shard_id="shard_0001",
            kb_id="kb-civil-law", data_dir=data_dir,
        )
        norm_text = "民事主体"
        query_ids, _, _ = engine.encode_query(norm_text)
        fused, _ = engine.recall(query_ids, top_n=10)
        entry_ids = [eid for eid, _ in fused]
        coords = engine.load_entry_coords(entry_ids)
        assert len(coords) > 0
        for eid, coord_seq in coords.items():
            assert len(coord_seq) > 0
            assert coord_seq[0].shape == (192,)
        engine.close()

    def test_get_entry_text(self, two_shards, data_dir):
        shard1, _ = two_shards
        engine = ShardEngine(
            db_path=shard1, shard_id="shard_0001",
            kb_id="kb-civil-law", data_dir=data_dir,
        )
        norm_text = "民事主体"
        query_ids, _, _ = engine.encode_query(norm_text)
        fused, _ = engine.recall(query_ids, top_n=10)
        entry_ids = [eid for eid, _ in fused]
        text_map = engine.get_entry_text(entry_ids)
        assert len(text_map) > 0
        for eid, text in text_map.items():
            assert len(text) > 0
        engine.close()


# ── MultiShardEngine 多分片测试 ─────────────────────────────────

class TestMultiShardEngine:
    def test_add_and_shard_count(self, two_shards, data_dir):
        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")
        assert engine.shard_count == 2
        assert engine.total_entry_count == 6
        engine.close()

    def test_basic_match(self, two_shards, data_dir):
        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")

        response = engine.match("民事主体的人身权利", top_k=5)
        assert len(response.results) > 0
        assert response.total_candidates > 0
        engine.close()

    def test_cross_shard_match(self, two_shards, data_dir):
        """查询应能跨分片召回候选。"""
        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")

        response = engine.match("违约责任", top_k=5)
        assert len(response.results) > 0
        result_kbs = {r.kb_id for r in response.results}
        assert result_kbs == {"kb-civil-law"}
        engine.close()

    def test_id_isolation(self, two_shards, data_dir):
        """entry_id 应含 kb_id:shard_id 前缀。"""
        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")

        response = engine.match("民事主体", top_k=5)
        assert len(response.results) > 0
        for r in response.results:
            assert r.entry_id.startswith("kb-civil-law:shard_")
            assert r.kb_id == "kb-civil-law"
            assert r.shard_id.startswith("shard_")
        engine.close()

    def test_multi_kb_match(self, three_shards, data_dir):
        """跨知识库查询：结果应标注不同 kb_id。"""
        shard1, shard2, shard3 = three_shards
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")
        engine.add_shard(shard3, "shard_0003", "kb-criminal-law")

        response = engine.match("法律", top_k=10)
        assert len(response.results) > 0
        all_kb_ids = {r.kb_id for r in response.results}
        assert "kb-civil-law" in all_kb_ids
        engine.close()

    def test_remove_shard(self, two_shards, data_dir):
        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")
        assert engine.shard_count == 2

        engine.remove_shard("shard_0001")
        assert engine.shard_count == 1

        response = engine.match("违约责任", top_k=5)
        assert len(response.results) > 0
        for r in response.results:
            assert r.shard_id == "shard_0002"
        engine.close()

    def test_empty_engine(self, data_dir):
        engine = MultiShardEngine(data_dir=data_dir)
        response = engine.match("测试", top_k=5)
        assert len(response.results) == 0
        assert response.total_candidates == 0
        engine.close()

    def test_shared_char_data(self, two_shards, data_dir):
        """多个分片应共享同一份 char_id_map / char_coord_map。"""
        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir)
        s1 = engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        s2 = engine.add_shard(shard2, "shard_0002", "kb-civil-law")

        assert s1.char_id_map is s2.char_id_map
        assert s1.char_coord_map is s2.char_coord_map
        engine.close()


# ── 线程安全测试 ─────────────────────────────────────────────────

class TestThreadSafety:
    def test_concurrent_match(self, two_shards, data_dir):
        """并发查询不应崩溃。"""
        import threading

        shard1, shard2 = two_shards
        engine = MultiShardEngine(data_dir=data_dir, max_workers=4)
        engine.add_shard(shard1, "shard_0001", "kb-civil-law")
        engine.add_shard(shard2, "shard_0002", "kb-civil-law")

        results: list[Exception] = []
        queries = ["民事主体", "违约责任", "法人", "合同义务", "违约金"]

        def run_query(q: str):
            try:
                resp = engine.match(q, top_k=5)
                assert len(resp.results) > 0
            except Exception as e:
                results.append(e)

        threads = [threading.Thread(target=run_query, args=(q,)) for q in queries]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 0, f"并发查询出错: {results}"
        engine.close()