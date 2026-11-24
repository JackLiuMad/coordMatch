"""Sharing module integration tests: Catalog, ShardPlanner, KnowledgeBaseManager, CKBExporter, CKBImporter.

验证：
1. Catalog 序列化 round-trip
2. ShardPlanner 混合分片策略
3. KnowledgeBaseManager 分片级增量更新（add/update/remove）
4. CKBExporter + CKBImporter 全链路 round-trip
5. v1.0 向后兼容
6. 坐标空间兼容性校验
"""

from __future__ import annotations
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from coordmatch.core.config import get_data_dir
from coordmatch.sharing import (
    Catalog, CatalogShard, CatalogFile,
    ShardPlanner, ShardPlan, plan_shards,
    KnowledgeBaseManager,
    CKBExporter, CKBImporter,
)
from coordmatch.sharing.shard_planner import FileInfo, sha256_file


@pytest.fixture
def data_dir() -> Path:
    return get_data_dir()


def _write_text_file(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ── Catalog 序列化测试 ──────────────────────────────────────────

class TestCatalog:
    def test_now_iso(self):
        ts = Catalog.now_iso()
        assert "T" in ts and ts.endswith("Z")

    def test_catalog_roundtrip(self):
        shard = CatalogShard(
            shard_id="shard_0001",
            filename="shards/shard_0001.db",
            db_sha256="abc123",
            db_size_bytes=1024,
            entry_count=100,
            source_files=["law1.txt"],
            created_at="2026-01-01T00:00:00Z",
        )
        file_meta = CatalogFile(
            file_id="deadbeef",
            source_file="law1.txt",
            file_hash="hash123",
            file_size_bytes=512,
            entry_count=100,
            shard_ids=["shard_0001"],
            indexed_at="2026-01-01T00:00:00Z",
        )
        catalog = Catalog(
            kb_id="kb-test",
            name="Test KB",
            version="1.0.0",
            total_entry_count=100,
            shard_count=1,
            shards=[shard],
            files=[file_meta],
            tags=["legal"],
        )

        d = catalog.to_dict()
        assert d["kb_id"] == "kb-test"
        assert len(d["shards"]) == 1
        assert len(d["files"]) == 1

        restored = Catalog.from_dict(d)
        assert restored.kb_id == "kb-test"
        assert restored.shards[0].shard_id == "shard_0001"
        assert restored.files[0].source_file == "law1.txt"
        assert restored.tags == ["legal"]

    def test_catalog_save_load(self, tmp_path):
        catalog = Catalog(
            kb_id="kb-save",
            name="Save Test",
            version="2.0.0",
            shards=[CatalogShard(
                shard_id="shard_0001",
                filename="shards/shard_0001.db",
                db_sha256="x",
                db_size_bytes=100,
                entry_count=5,
                source_files=["a.txt"],
                created_at="2026-01-01T00:00:00Z",
            )],
        )
        path = tmp_path / "catalog.json"
        catalog.save(path)
        assert path.exists()

        loaded = Catalog.load(path)
        assert loaded.kb_id == "kb-save"
        assert loaded.version == "2.0.0"
        assert loaded.shards[0].entry_count == 5

    def test_catalog_from_dict_defaults(self):
        restored = Catalog.from_dict({"kb_id": "kb-min"})
        assert restored.kb_id == "kb-min"
        assert restored.ckb_format_version == "2.0"
        assert restored.shards == []
        assert restored.files == []


# ── ShardPlanner 分片规划测试 ──────────────────────────────────

class TestShardPlanner:
    def test_single_file_single_shard(self):
        files = [FileInfo("a.txt", "hash_a", 100, 500)]
        plans = plan_shards(files)
        assert len(plans) == 1
        assert plans[0].shard_id == "shard_0000"
        assert plans[0].entry_count == 500
        assert plans[0].entry_range_start == 0
        assert plans[0].entry_range_end == 500

    def test_large_file_split(self):
        files = [FileInfo("big.txt", "hash", 1000, 120000)]
        plans = plan_shards(files, threshold=50000)
        assert len(plans) == 3
        assert plans[0].entry_count == 50000
        assert plans[1].entry_count == 50000
        assert plans[2].entry_count == 20000
        assert plans[0].entry_range_start == 0
        assert plans[2].entry_range_end == 120000

    def test_multiple_files(self):
        files = [
            FileInfo("a.txt", "h1", 100, 100),
            FileInfo("b.txt", "h2", 200, 200),
            FileInfo("c.txt", "h3", 300, 300),
        ]
        plans = plan_shards(files)
        assert len(plans) == 3
        assert plans[0].shard_id == "shard_0000"
        assert plans[1].shard_id == "shard_0001"
        assert plans[2].shard_id == "shard_0002"

    def test_start_seq(self):
        files = [FileInfo("a.txt", "h", 100, 50)]
        plans = plan_shards(files, start_seq=5)
        assert plans[0].shard_id == "shard_0005"

    def test_planner_class(self):
        planner = ShardPlanner(threshold=100)
        files = [FileInfo("a.txt", "h", 100, 150)]
        plans = planner.plan(files)
        assert len(plans) == 2
        assert plans[0].entry_count == 100
        assert plans[1].entry_count == 50

    def test_collect_file_info(self, tmp_path):
        fp = _write_text_file(tmp_path / "test.txt", ["line1", "line2", "line3"])
        infos = ShardPlanner.collect_file_info([fp])
        assert len(infos) == 1
        assert infos[0].source_file == "test.txt"
        assert infos[0].entry_count == 3
        assert infos[0].file_size_bytes > 0
        assert len(infos[0].file_hash) == 64

    def test_sha256_file(self, tmp_path):
        fp = _write_text_file(tmp_path / "hash_test.txt", ["hello"])
        h = sha256_file(fp)
        assert len(h) == 64


# ── KnowledgeBaseManager 增量更新测试 ──────────────────────────

class TestKnowledgeBaseManager:
    @pytest.fixture
    def kb_manager(self, tmp_path, data_dir):
        return KnowledgeBaseManager(
            kb_dir=tmp_path / "kb",
            data_dir=data_dir,
            kb_id="kb-test",
        )

    @pytest.fixture
    def sample_files(self, tmp_path):
        f1 = _write_text_file(tmp_path / "src" / "civil.txt", [
            "民事主体的人身权利财产权利以及其他合法权益受法律保护",
            "民事主体按照自己的意愿依法设立法人组织",
            "法人应当有自己的名称组织机构住所",
        ])
        f2 = _write_text_file(tmp_path / "src" / "contract.txt", [
            "当事人应当按照约定全面履行自己的义务",
            "当事人一方不履行合同义务应当承担违约责任",
        ])
        return [f1, f2]

    def test_add_files(self, kb_manager, sample_files):
        new_ids = kb_manager.add_files(sample_files)
        assert len(new_ids) == 2

        catalog = kb_manager.load_catalog()
        assert catalog is not None
        assert catalog.shard_count == 2
        assert catalog.total_entry_count == 5
        assert len(catalog.files) == 2

    def test_add_files_creates_shard_dbs(self, kb_manager, sample_files):
        kb_manager.add_files(sample_files)
        shard_dbs = kb_manager.list_shards()
        assert len(shard_dbs) == 2
        for db_path in shard_dbs:
            assert db_path.exists()
            conn = sqlite3.connect(str(db_path))
            count = conn.execute("SELECT COUNT(*) FROM kb_entry").fetchone()[0]
            conn.close()
            assert count > 0

    def test_add_duplicate_files_skipped(self, kb_manager, sample_files):
        kb_manager.add_files(sample_files)
        new_ids = kb_manager.add_files(sample_files)
        assert len(new_ids) == 0

        catalog = kb_manager.load_catalog()
        assert catalog.shard_count == 2

    def test_get_file_status(self, kb_manager, sample_files):
        kb_manager.add_files(sample_files)
        status = kb_manager.get_file_status()
        assert len(status) == 2
        names = {s["source_file"] for s in status}
        assert "civil.txt" in names
        assert "contract.txt" in names
        for s in status:
            assert s["entry_count"] > 0
            assert len(s["shard_ids"]) > 0

    def test_remove_file(self, kb_manager, sample_files):
        kb_manager.add_files(sample_files)
        removed = kb_manager.remove_file("civil.txt")
        assert len(removed) == 1

        catalog = kb_manager.load_catalog()
        assert catalog.shard_count == 1
        remaining_names = {f.source_file for f in catalog.files}
        assert "civil.txt" not in remaining_names
        assert "contract.txt" in remaining_names

    def test_update_file(self, kb_manager, sample_files, tmp_path):
        kb_manager.add_files(sample_files)

        modified = _write_text_file(tmp_path / "src" / "civil.txt", [
            "民事主体的人身权利财产权利受法律保护",
            "法人应当有自己的名称组织机构住所",
            "民事活动应当遵循自愿公平诚信原则",
            "民事主体依法享有债权",
        ])
        rebuilt = kb_manager.update_file(modified)
        assert len(rebuilt) == 1

        catalog = kb_manager.load_catalog()
        civil_file = [f for f in catalog.files if f.source_file == "civil.txt"][0]
        assert civil_file.entry_count == 4

    def test_kb_entry_has_file_id_shard_id(self, kb_manager, sample_files):
        kb_manager.add_files(sample_files)
        for db_path in kb_manager.list_shards():
            conn = sqlite3.connect(str(db_path))
            row = conn.execute(
                "SELECT file_id, shard_id FROM kb_entry WHERE file_id IS NOT NULL LIMIT 1"
            ).fetchone()
            conn.close()
            assert row is not None
            assert row[0] is not None
            assert row[1] is not None

    def test_kb_file_table_populated(self, kb_manager, sample_files):
        kb_manager.add_files(sample_files)
        for db_path in kb_manager.list_shards():
            conn = sqlite3.connect(str(db_path))
            count = conn.execute("SELECT COUNT(*) FROM kb_file").fetchone()[0]
            conn.close()
            assert count >= 1


# ── CKBExporter + CKBImporter 全链路测试 ───────────────────────

class TestCKBExportImport:
    @pytest.fixture
    def built_kb(self, tmp_path, data_dir):
        kb_dir = tmp_path / "kb"
        manager = KnowledgeBaseManager(
            kb_dir=kb_dir, data_dir=data_dir, kb_id="kb-export-test",
        )
        files = [
            _write_text_file(tmp_path / "src" / "law1.txt", [
                "民事主体的人身权利财产权利受法律保护",
                "法人应当有自己的名称组织机构住所",
            ]),
            _write_text_file(tmp_path / "src" / "law2.txt", [
                "当事人应当按照约定全面履行自己的义务",
                "违约金过高时可以请求适当减少",
            ]),
        ]
        manager.add_files(files)
        return kb_dir, manager

    def test_export_creates_ckb(self, built_kb, tmp_path, data_dir):
        kb_dir, _ = built_kb
        output = tmp_path / "export.ckb"
        result = CKBExporter.export(
            kb_dir=kb_dir, output_path=output,
            name="Test KB", version="1.0.0",
            data_dir=data_dir,
        )
        assert result == output
        assert output.exists()

        with zipfile.ZipFile(output, "r") as zf:
            names = zf.namelist()
            assert "catalog.json" in names
            assert "coord_space_fingerprint.json" in names
            shard_files = [n for n in names if n.startswith("shards/")]
            assert len(shard_files) == 2

    def test_export_import_roundtrip(self, built_kb, tmp_path, data_dir):
        kb_dir, manager = built_kb
        ckb_path = tmp_path / "roundtrip.ckb"
        CKBExporter.export(
            kb_dir=kb_dir, output_path=ckb_path,
            name="Roundtrip KB", version="1.0.0",
            data_dir=data_dir,
        )

        import_dir = tmp_path / "imported"
        result = CKBImporter.import_(
            ckb_path=ckb_path, output_kb_dir=import_dir, data_dir=data_dir,
        )
        assert result.success
        assert result.shard_count == 2
        assert result.entry_count == 4

        assert (import_dir / "catalog.json").exists()
        imported_shards = sorted((import_dir / "shards").glob("shard_*.db"))
        assert len(imported_shards) == 2

    def test_check_compatibility_compatible(self, built_kb, tmp_path, data_dir):
        kb_dir, _ = built_kb
        ckb_path = tmp_path / "compat.ckb"
        CKBExporter.export(
            kb_dir=kb_dir, output_path=ckb_path,
            data_dir=data_dir,
        )
        result = CKBImporter.check_compatibility(ckb_path, data_dir)
        assert result.compatible
        assert len(result.errors) == 0

    def test_check_compatibility_incompatible(self, tmp_path, data_dir):
        ckb_path = tmp_path / "bad.ckb"
        with zipfile.ZipFile(ckb_path, "w") as zf:
            catalog = {
                "ckb_format_version": "2.0",
                "coord_space_fingerprint": {
                    "coord_full_dim": 128,
                    "active_dims": 32,
                    "id_total_length": 21,
                    "s_segment_chars": 6,
                    "space_version": "v1.0",
                },
            }
            zf.writestr("catalog.json", json.dumps(catalog))
            zf.writestr("coord_space_fingerprint.json", json.dumps(catalog["coord_space_fingerprint"]))

        result = CKBImporter.check_compatibility(ckb_path, data_dir)
        assert not result.compatible
        assert len(result.errors) > 0

    def test_import_preserves_entry_data(self, built_kb, tmp_path, data_dir):
        kb_dir, _ = built_kb
        ckb_path = tmp_path / "preserve.ckb"
        CKBExporter.export(kb_dir=kb_dir, output_path=ckb_path, data_dir=data_dir)

        import_dir = tmp_path / "imported_preserve"
        CKBImporter.import_(ckb_path, import_dir, data_dir)

        for db_path in sorted((import_dir / "shards").glob("shard_*.db")):
            conn = sqlite3.connect(str(db_path))
            entries = conn.execute("SELECT content_text FROM kb_entry").fetchall()
            conn.close()
            assert len(entries) > 0
            for (text,) in entries:
                assert len(text) > 0


# ── v1.0 向后兼容测试 ──────────────────────────────────────────

class TestV1BackwardCompat:
    def test_export_single_db(self, tmp_path, data_dir):
        from coordmatch.service.cli.cli import cmd_index
        import argparse

        input_dir = tmp_path / "input"
        input_dir.mkdir()
        (input_dir / "doc1.txt").write_text("民事主体的人身权利受法律保护", encoding="utf-8")
        (input_dir / "doc2.txt").write_text("法人应当有自己的名称组织机构住所", encoding="utf-8")

        db_path = tmp_path / "knowledge.db"
        args = argparse.Namespace(
            command="index", kb_id="kb-v1",
            input=str(input_dir), output_db=str(db_path),
        )
        cmd_index(args)

        ckb_path = tmp_path / "v1_compat.ckb"
        result = CKBExporter.export_single_db(
            db_path=db_path, output_path=ckb_path,
            name="V1 KB", version="1.0.0",
            data_dir=data_dir,
        )
        assert result.exists()

        with zipfile.ZipFile(ckb_path, "r") as zf:
            names = zf.namelist()
            assert "catalog.json" in names
            assert "shards/shard_0001.db" in names

    def test_import_v1_manifest_format(self, tmp_path, data_dir):
        from coordmatch.service.cli.cli import cmd_index
        import argparse

        input_dir = tmp_path / "input"
        input_dir.mkdir()
        (input_dir / "doc.txt").write_text("民事主体的人身权利受法律保护", encoding="utf-8")

        db_path = tmp_path / "knowledge.db"
        args = argparse.Namespace(
            command="index", kb_id="kb-v1-manifest",
            input=str(input_dir), output_db=str(db_path),
        )
        cmd_index(args)

        ckb_path = tmp_path / "v1_manifest.ckb"
        with zipfile.ZipFile(ckb_path, "w", zipfile.ZIP_DEFLATED) as zf:
            manifest = {
                "kb_id": "kb-v1-manifest",
                "name": "V1 Manifest KB",
                "version": "1.0.0",
                "space_version": "v1.0",
                "text_norm_version": "tn-v1.0",
                "coord_space_fingerprint": {
                    "coord_full_dim": 192,
                    "active_dims": 64,
                    "id_total_length": 21,
                    "s_segment_chars": 6,
                    "space_version": "v1.0",
                },
            }
            zf.writestr("manifest.json", json.dumps(manifest))
            zf.write(db_path, "knowledge.db")

        import_dir = tmp_path / "imported_v1"
        result = CKBImporter.import_(ckb_path, import_dir, data_dir)
        assert result.success
        assert result.shard_count == 1
        assert result.entry_count == 1

        assert (import_dir / "catalog.json").exists()
        assert (import_dir / "shards" / "shard_0001.db").exists()