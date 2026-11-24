"""M2 端到端集成测试：T6 流水线 CLI 全流程验证。

验证链路: 文档解析 → 文本规范化 → 条目切分 → 坐标化+ID生成 → 建索引 → 写入 SQLite DB
依赖: data/ 下三表（char_coordinate/char_features/char_id_map）已生成且 SHA256 与 manifest 一致。
"""

from __future__ import annotations
import argparse
import json
import sqlite3
from pathlib import Path

import pytest

from coordmatch.service.cli.cli import cmd_index
from coordmatch.storage.schema import init_db
from coordmatch.storage.store import Store


@pytest.fixture
def run_pipeline(tmp_path):
    """运行流水线，返回 DB 路径。"""
    def _run(input_text: str, kb_id: str = "test_kb", filename: str = "sample.txt"):
        input_dir = tmp_path / f"input_{kb_id}"
        input_dir.mkdir(exist_ok=True)
        (input_dir / filename).write_text(input_text, encoding="utf-8")

        db_path = tmp_path / f"index_{kb_id}.db"
        args = argparse.Namespace(
            command="index",
            kb_id=kb_id,
            input=str(input_dir),
            output_db=str(db_path),
        )
        cmd_index(args)
        return db_path
    return _run


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


# ── 基本流程 ──────────────────────────────────────────────────────

class TestBasicIndexing:
    def test_db_created(self, run_pipeline, tmp_path):
        db_path = run_pipeline("你好世界\n语义坐标")
        assert db_path.exists()

    def test_kb_entry_count(self, run_pipeline):
        db_path = run_pipeline("你好世界\n语义坐标")
        conn = _connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM kb_entry").fetchone()[0]
        assert count == 2
        conn.close()

    def test_kb_entry_content(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT * FROM kb_entry").fetchone()
        assert row["content_raw"] == "你好世界"
        assert row["content_text"] == "你好世界"
        assert row["kb_id"] == "test_kb"
        assert row["entry_id"].startswith("test_kb_sample_")
        conn.close()

    def test_entry_id_format(self, run_pipeline):
        db_path = run_pipeline("第一行\n第二行\n第三行")
        conn = _connect(db_path)
        ids = [r[0] for r in conn.execute("SELECT entry_id FROM kb_entry ORDER BY entry_id")]
        assert len(ids) == 3
        assert ids[0].startswith("test_kb_sample_")
        assert ids[1] > ids[0]
        assert ids[2] > ids[1]
        conn.close()

    def test_empty_lines_skipped(self, run_pipeline):
        db_path = run_pipeline("有内容\n\n\n也有内容")
        conn = _connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM kb_entry").fetchone()[0]
        assert count == 2
        conn.close()


class TestQualityFlag:
    def test_normal_all_covered(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT quality_flag FROM kb_entry").fetchone()
        assert row[0] == "normal"
        conn.close()

    def test_degraded_with_uncovered_char(self, run_pipeline):
        db_path = run_pipeline("你好𠀀世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT quality_flag, id_sequence FROM kb_entry").fetchone()
        assert row[0] == "degraded"
        ids = json.loads(row[1])
        assert len(ids) == 5
        conn.close()


class TestIdSequence:
    def test_id_sequence_length_matches_chars(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT id_sequence, content_text FROM kb_entry").fetchone()
        ids = json.loads(row[0])
        assert len(ids) == len(row[1])
        conn.close()

    def test_id_sequence_not_placeholder(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT id_sequence FROM kb_entry").fetchone()
        ids = json.loads(row[0])
        for cid in ids:
            assert cid != "??" * 10 + "?"
            assert len(cid) > 0
        conn.close()

    def test_same_char_same_id(self, run_pipeline):
        db_path = run_pipeline("你你你")
        conn = _connect(db_path)
        row = conn.execute("SELECT id_sequence FROM kb_entry").fetchone()
        ids = json.loads(row[0])
        assert ids[0] == ids[1] == ids[2]
        conn.close()


class TestSegInverted:
    def test_seg_inverted_has_rows(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM seg_inverted").fetchone()[0]
        assert count == 4
        conn.close()

    def test_seg_inverted_seg_name_s(self, run_pipeline):
        db_path = run_pipeline("你好")
        conn = _connect(db_path)
        rows = conn.execute("SELECT DISTINCT seg_name FROM seg_inverted").fetchall()
        assert all(r[0] == "S" for r in rows)
        conn.close()

    def test_seg_inverted_position(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        positions = [r[0] for r in conn.execute(
            "SELECT position FROM seg_inverted ORDER BY position"
        )]
        assert positions == [0, 1, 2, 3]
        conn.close()

    def test_seg_inverted_entry_link(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        entry_ids = set(r[0] for r in conn.execute(
            "SELECT DISTINCT entry_id FROM seg_inverted"
        ))
        kb_entries = set(r[0] for r in conn.execute("SELECT entry_id FROM kb_entry"))
        assert entry_ids == kb_entries
        conn.close()


class TestEntryCharSet:
    def test_char_set_count(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM entry_char_set").fetchone()[0]
        assert count == 4
        conn.close()

    def test_char_set_dedup(self, run_pipeline):
        db_path = run_pipeline("你你你")
        conn = _connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM entry_char_set").fetchone()[0]
        assert count == 1
        conn.close()

    def test_char_set_content(self, run_pipeline):
        db_path = run_pipeline("你好")
        conn = _connect(db_path)
        chars = set(r[0] for r in conn.execute("SELECT char FROM entry_char_set"))
        assert chars == {"你", "好"}
        conn.close()


class TestVersionManifest:
    def test_version_manifest_inserted(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT * FROM version_manifest").fetchone()
        assert row is not None
        assert row["space_version"]
        assert row["text_norm_version"]
        assert len(row["coord_table_hash"]) == 64
        assert len(row["feature_table_hash"]) == 64
        assert len(row["id_table_hash"]) == 64
        conn.close()

    def test_version_manifest_generated_by(self, run_pipeline):
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT generated_by FROM version_manifest").fetchone()
        assert row[0] == "coord-pipeline"
        conn.close()


class TestNormalizationInPipeline:
    def test_fullwidth_normalized(self, run_pipeline):
        db_path = run_pipeline("ＡＢＣ")
        conn = _connect(db_path)
        row = conn.execute("SELECT content_text, content_raw FROM kb_entry").fetchone()
        assert row[0] == "ABC"
        assert row[1] == "ＡＢＣ"
        conn.close()

    def test_content_hash_matches_raw(self, run_pipeline):
        import hashlib
        db_path = run_pipeline("你好世界")
        conn = _connect(db_path)
        row = conn.execute("SELECT content_hash, content_raw FROM kb_entry").fetchone()
        expected = hashlib.sha256(row[1].encode("utf-8")).hexdigest()
        assert row[0] == expected
        conn.close()

    def test_norm_offset_map_present(self, run_pipeline):
        db_path = run_pipeline("ＡＢＣ")
        conn = _connect(db_path)
        row = conn.execute("SELECT norm_offset_map FROM kb_entry").fetchone()
        offset_map = json.loads(row[0])
        assert len(offset_map) == 3
        conn.close()


class TestMultipleDocuments:
    def test_two_files_indexed(self, run_pipeline, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir(exist_ok=True)
        (input_dir / "a.txt").write_text("文档甲", encoding="utf-8")
        (input_dir / "b.txt").write_text("文档乙", encoding="utf-8")

        db_path = tmp_path / "index.db"
        args = argparse.Namespace(
            command="index", kb_id="multi",
            input=str(input_dir), output_db=str(db_path),
        )
        cmd_index(args)

        conn = _connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM kb_entry").fetchone()[0]
        assert count == 2
        kbs = set(r[0] for r in conn.execute("SELECT kb_id FROM kb_entry"))
        assert kbs == {"multi"}
        conn.close()

    def test_coord_seq_ref_distinct(self, run_pipeline, tmp_path):
        input_dir = tmp_path / "input"
        input_dir.mkdir(exist_ok=True)
        (input_dir / "a.txt").write_text("甲\n乙", encoding="utf-8")
        (input_dir / "b.txt").write_text("丙", encoding="utf-8")

        db_path = tmp_path / "index.db"
        args = argparse.Namespace(
            command="index", kb_id="ref",
            input=str(input_dir), output_db=str(db_path),
        )
        cmd_index(args)

        conn = _connect(db_path)
        refs = [r[0] for r in conn.execute("SELECT coord_seq_ref FROM kb_entry ORDER BY coord_seq_ref")]
        assert len(refs) == 3
        assert len(set(refs)) == 3
        conn.close()


class TestReproducibility:
    def test_same_input_same_hash(self, run_pipeline, tmp_path):
        text = "语义坐标匹配系统"
        db1 = run_pipeline(text, kb_id="r1")
        db2 = run_pipeline(text, kb_id="r2")

        conn1 = _connect(db1)
        conn2 = _connect(db2)
        h1 = conn1.execute("SELECT content_hash FROM kb_entry").fetchone()[0]
        h2 = conn2.execute("SELECT content_hash FROM kb_entry").fetchone()[0]
        assert h1 == h2
        conn1.close()
        conn2.close()

    def test_same_input_same_id_sequence(self, run_pipeline, tmp_path):
        text = "你好世界"
        db1 = run_pipeline(text, kb_id="s1")
        db2 = run_pipeline(text, kb_id="s2")

        conn1 = _connect(db1)
        conn2 = _connect(db2)
        ids1 = conn1.execute("SELECT id_sequence FROM kb_entry").fetchone()[0]
        ids2 = conn2.execute("SELECT id_sequence FROM kb_entry").fetchone()[0]
        assert ids1 == ids2
        conn1.close()
        conn2.close()