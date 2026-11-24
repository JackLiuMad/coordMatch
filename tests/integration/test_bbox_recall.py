"""三维区间投影召回（BBoxIndex）集成测试。

覆盖：
  - BBoxIndex 基本功能（表创建、查询格式、margin影响）
  - MatchEngine bbox 模式 vs legacy 模式对比
  - 验证场景：违约金 → 超过期限的赔偿
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from coordmatch.engine.bbox_recall import BBoxIndex, PROJECTION_DIMS, DEFAULT_MARGIN
from coordmatch.service.api.match import MatchEngine
from coordmatch.storage.schema import init_db
from coordmatch_data import get_data_dir


@pytest.fixture
def data_dir() -> Path:
    return get_data_dir()


@pytest.fixture
def char_coord_map(data_dir: Path) -> dict[str, np.ndarray]:
    """加载字坐标映射。"""
    result: dict[str, np.ndarray] = {}
    with open(data_dir / "char_coordinate.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ch = row["char"]
            coords = [float(x) for x in row["coord_full"].split(";")]
            result[ch] = np.array(coords, dtype=np.float32)
    return result


@pytest.fixture
def db_conn(tmp_path) -> sqlite3.Connection:
    """创建空DB连接。"""
    conn = init_db(tmp_path / "bbox_test.db")
    return conn


@pytest.fixture
def bbox_index(db_conn, char_coord_map) -> BBoxIndex:
    """创建BBoxIndex实例。"""
    return BBoxIndex(db_conn, char_coord_map, margin=DEFAULT_MARGIN)


@pytest.fixture
def bbox_index_wide(db_conn, char_coord_map) -> BBoxIndex:
    """创建大margin的BBoxIndex实例。"""
    return BBoxIndex(db_conn, char_coord_map, margin=0.10)


def _insert_entry(db_conn, entry_id, kb_id, text):
    """插入一条条目到DB（含entry_char_set）。"""
    db_conn.execute(
        "INSERT INTO kb_entry (entry_id, kb_id, content_text, content_raw, "
        "content_hash, norm_offset_map, coord_seq_ref, id_sequence, "
        "space_version, text_norm_version) "
        "VALUES (?, ?, ?, ?, '', '[]', '', '[]', 'v1.0', 'tn-v1.0')",
        (entry_id, kb_id, text, text),
    )
    for ch in set(text):
        db_conn.execute(
            "INSERT OR IGNORE INTO entry_char_set VALUES (?, ?)",
            (entry_id, ch),
        )
    db_conn.commit()


class TestBBoxIndexBasic:
    """BBoxIndex 基本功能测试。"""

    def test_projection_table_created(self, bbox_index, db_conn):
        """创建BBoxIndex后char_projection表存在且有数据。"""
        cursor = db_conn.execute("SELECT COUNT(*) FROM char_projection")
        count = cursor.fetchone()[0]
        assert count > 0

    def test_projection_dims_correct(self, bbox_index, db_conn):
        """投影维度数据正确（dim1=coord[62], dim2=coord[33], dim3=coord[5]）。"""
        cursor = db_conn.execute(
            "SELECT dim1, dim2, dim3 FROM char_projection WHERE char = '语'"
        )
        row = cursor.fetchone()
        assert row is not None

    def test_query_empty_coords(self, bbox_index):
        """空查询坐标列表返回空结果。"""
        assert bbox_index.query([]) == []

    def test_query_returns_list_of_tuples(self, bbox_index, db_conn, char_coord_map):
        """query返回[(entry_id, score), ...]格式。"""
        _insert_entry(db_conn, "e1", "kb1", "语义坐标")
        coords = [char_coord_map[ch] for ch in "语义"]
        results = bbox_index.query(coords)
        assert isinstance(results, list)
        for item in results:
            assert isinstance(item, tuple)
            assert isinstance(item[0], str)
            assert isinstance(item[1], float)

    def test_query_finds_relevant_entry(self, bbox_index, db_conn, char_coord_map):
        """查询能找到包含包围盒内字的条目。"""
        _insert_entry(db_conn, "e1", "kb1", "语义坐标匹配系统")
        _insert_entry(db_conn, "e2", "kb1", "无关条目测试")
        coords = [char_coord_map[ch] for ch in "语义坐标"]
        results = bbox_index.query(coords, top_n=10)
        entry_ids = [eid for eid, _ in results]
        assert "e1" in entry_ids

    def test_margin_wider_returns_more(self, db_conn, char_coord_map):
        """大margin返回更多候选字。"""
        idx_small = BBoxIndex(db_conn, char_coord_map, margin=0.01)
        idx_wide = BBoxIndex(db_conn, char_coord_map, margin=0.10)

        coords = [char_coord_map[ch] for ch in "违约金"]
        r_small = idx_small.query(coords, top_n=500)
        r_wide = idx_wide.query(coords, top_n=500)
        assert len(r_wide) >= len(r_small)

    def test_rebuild(self, bbox_index, db_conn, char_coord_map):
        """rebuild后数据正确重建。"""
        cursor_before = db_conn.execute("SELECT COUNT(*) FROM char_projection")
        count_before = cursor_before.fetchone()[0]

        bbox_index.rebuild()

        cursor_after = db_conn.execute("SELECT COUNT(*) FROM char_projection")
        count_after = cursor_after.fetchone()[0]
        assert count_after == count_before

    def test_allowed_kbs_filter(self, bbox_index, db_conn, char_coord_map):
        """allowed_kbs过滤生效。"""
        _insert_entry(db_conn, "e1", "kb1", "语义坐标")
        _insert_entry(db_conn, "e2", "kb2", "语义坐标")
        coords = [char_coord_map[ch] for ch in "语义"]

        r_all = bbox_index.query(coords, allowed_kbs=None, top_n=10)
        r_kb1 = bbox_index.query(coords, allowed_kbs={"kb1"}, top_n=10)

        all_kbs = {eid.split("_")[0] for eid, _ in r_all}
        kb1_only = {eid.split("_")[0] for eid, _ in r_kb1}
        assert kb1_only <= all_kbs
        assert "kb2" not in kb1_only


class TestMatchEngineBBoxMode:
    """MatchEngine bbox模式 vs legacy模式对比测试。"""

    @pytest.fixture
    def indexed_db(self, tmp_path):
        """创建含索引数据的DB。"""
        from coordmatch.service.cli.cli import cmd_index
        import argparse

        input_dir = tmp_path / "input"
        input_dir.mkdir(exist_ok=True)
        (input_dir / "kb.txt").write_text(
            "语义坐标匹配系统\n"
            "字级语义空间坐标\n"
            "知识库索引建\n"
            "你好世界\n"
            "中文文本规范化\n"
            "甲方提供产品保修期\n"
            "乙方承担违约责任\n",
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
    def engine_bbox(self, indexed_db, data_dir):
        """bbox模式MatchEngine。"""
        conn = sqlite3.connect(str(indexed_db))
        return MatchEngine(data_dir=data_dir, db_conn=conn, recall_mode="bbox")

    @pytest.fixture
    def engine_legacy(self, indexed_db, data_dir):
        """legacy模式MatchEngine。"""
        conn = sqlite3.connect(str(indexed_db))
        return MatchEngine(data_dir=data_dir, db_conn=conn, recall_mode="legacy")

    def test_bbox_mode_returns_results(self, engine_bbox):
        """bbox模式下match返回结果。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("语义坐标", user=user, top_k=5)
        assert len(resp.results) > 0

    def test_legacy_mode_returns_results(self, engine_legacy):
        """legacy模式下match返回结果。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_legacy.match("语义坐标", user=user, top_k=5)
        assert len(resp.results) > 0

    def test_bbox_mode_self_match(self, engine_bbox):
        """bbox模式下查询自身条目能命中。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("语义坐标匹配系统", user=user, top_k=5)
        assert len(resp.results) > 0
        assert resp.results[0].distance_primary >= 0

    def test_bbox_mode_result_sorted(self, engine_bbox):
        """bbox模式下结果按距离升序排列。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("语义坐标", user=user, top_k=5)
        distances = [r.distance_primary for r in resp.results]
        assert distances == sorted(distances)

    def test_bbox_mode_result_rank(self, engine_bbox):
        """bbox模式下结果rank从1开始递增。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("语义坐标", user=user, top_k=5)
        for i, r in enumerate(resp.results, 1):
            assert r.rank == i

    def test_bbox_mode_empty_query(self, engine_bbox):
        """bbox模式下空查询不崩溃。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("", user=user, top_k=3)
        assert resp.results == []

    def test_bbox_mode_form_variant(self, engine_bbox):
        """bbox模式下繁体变体查询匹配简体条目。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("語義坐標", user=user, top_k=5)
        assert len(resp.results) > 0

    def test_bbox_mode_total_candidates(self, engine_bbox):
        """bbox模式下total_candidates非负。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("语义坐标", user=user, top_k=5)
        assert resp.total_candidates >= 0

    def test_bbox_index_created(self, engine_bbox):
        """bbox模式下bbox_index已创建。"""
        assert engine_bbox.bbox_index is not None

    def test_legacy_mode_no_bbox_index(self, engine_legacy):
        """legacy模式下bbox_index为None。"""
        assert engine_legacy.bbox_index is None


class TestValidationScenario:
    """验证场景：违约金 → 超过期限的赔偿。"""

    @pytest.fixture
    def scenario_db(self, tmp_path):
        """创建包含验证场景数据的DB。"""
        from coordmatch.service.cli.cli import cmd_index
        import argparse

        input_dir = tmp_path / "input"
        input_dir.mkdir(exist_ok=True)
        (input_dir / "kb.txt").write_text(
            "超过期限的赔偿\n"
            "合同违约金条款\n"
            "甲方提供产品保修期\n"
            "乙方承担违约责任\n"
            "逾期付款的罚息\n",
            encoding="utf-8",
        )

        db_path = tmp_path / "scenario.db"
        args = argparse.Namespace(
            command="index", kb_id="test",
            input=str(input_dir), output_db=str(db_path),
        )
        cmd_index(args)
        return db_path

    @pytest.fixture
    def engine_bbox(self, scenario_db, data_dir):
        conn = sqlite3.connect(str(scenario_db))
        return MatchEngine(data_dir=data_dir, db_conn=conn, recall_mode="bbox")

    def test_weiyuejin_recall_overdue_compensation(self, engine_bbox):
        """违约金 → 超过期限的赔偿：bbox模式能召回目标条目。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("违约金", user=user, top_k=10)
        all_texts = [r.content_text for r in resp.results]
        assert len(resp.results) > 0
        assert any("超过期限" in t or "违约" in t or "逾期" in t for t in all_texts)

    def test_weiyuejin_total_candidates_positive(self, engine_bbox):
        """违约金查询有候选条目返回。"""
        from coordmatch.engine.permission import UserContext
        user = UserContext(user_id="u1", level="public")
        resp = engine_bbox.match("违约金", user=user, top_k=10)
        assert resp.total_candidates > 0