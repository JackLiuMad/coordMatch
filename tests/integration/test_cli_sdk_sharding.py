"""CLI + SDK 集成测试：分片构建/导出导入/查询全链路。

验证：
1. CLI build-sharded → match-sharded 全链路
2. CLI export → import round-trip
3. SDK build_sharded → load_knowledge_base → match_sharded
4. SDK export_ckb → import_ckb round-trip
"""

from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

import pytest

from coordmatch.core.config import get_data_dir


def _write_text_file(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    import os
    env = {
        "PYTHONPATH": "src;coordmatch-data/src",
        "PYTHONIOENCODING": "utf-8",
        "PATH": os.environ.get("PATH", ""),
    }
    return subprocess.run(
        [sys.executable, "-m", "coordmatch.service.cli.cli"] + args,
        capture_output=True, text=True, encoding="utf-8",
        env=env, timeout=60,
    )


@pytest.fixture
def input_dir(tmp_path):
    d = tmp_path / "input"
    _write_text_file(d / "civil.txt", [
        "民事主体的人身权利财产权利以及其他合法权益受法律保护",
        "民事主体按照自己的意愿依法设立法人组织",
        "法人应当有自己的名称组织机构住所",
    ])
    _write_text_file(d / "contract.txt", [
        "当事人应当按照约定全面履行自己的义务",
        "当事人一方不履行合同义务应当承担违约责任",
    ])
    return d


# ── CLI 集成测试 ────────────────────────────────────────────────

class TestCLIBuildSharded:
    def test_build_sharded(self, tmp_path, input_dir):
        kb_dir = tmp_path / "kb"
        result = _run_cli([
            "build-sharded",
            "--kb-id", "kb-cli-test",
            "--input", str(input_dir),
            "--kb-dir", str(kb_dir),
        ])
        assert result.returncode == 0, result.stderr
        assert "完成" in result.stdout
        assert (kb_dir / "catalog.json").exists()
        assert len(list((kb_dir / "shards").glob("shard_*.db"))) == 2

    def test_match_sharded(self, tmp_path, input_dir):
        kb_dir = tmp_path / "kb"
        _run_cli([
            "build-sharded", "--kb-id", "kb-cli-test",
            "--input", str(input_dir), "--kb-dir", str(kb_dir),
        ])
        result = _run_cli([
            "match-sharded",
            "--kb-id", "kb-cli-test",
            "--kb-dir", str(kb_dir),
            "--query", "民事主体的人身权利",
            "--top-k", "5",
        ])
        assert result.returncode == 0, result.stderr
        assert "结果" in result.stdout

    def test_export_import_roundtrip(self, tmp_path, input_dir):
        kb_dir = tmp_path / "kb"
        _run_cli([
            "build-sharded", "--kb-id", "kb-cli-test",
            "--input", str(input_dir), "--kb-dir", str(kb_dir),
        ])
        ckb_path = tmp_path / "export.ckb"
        result = _run_cli([
            "export", "--kb-dir", str(kb_dir), "--output", str(ckb_path),
            "--name", "CLI Test KB", "--version", "1.0.0",
        ])
        assert result.returncode == 0, result.stderr
        assert ckb_path.exists()

        import_dir = tmp_path / "imported"
        result = _run_cli([
            "import", "--ckb", str(ckb_path), "--output-dir", str(import_dir),
        ])
        assert result.returncode == 0, result.stderr
        assert "成功" in result.stdout
        assert (import_dir / "catalog.json").exists()

    def test_add_files(self, tmp_path, input_dir):
        kb_dir = tmp_path / "kb"
        _run_cli([
            "build-sharded", "--kb-id", "kb-cli-test",
            "--input", str(input_dir), "--kb-dir", str(kb_dir),
        ])
        extra = _write_text_file(tmp_path / "extra" / "penalty.txt", [
            "犯罪分子应当受到刑罚处罚",
        ])
        result = _run_cli([
            "add-files", "--kb-id", "kb-cli-test",
            "--kb-dir", str(kb_dir), "--input", str(extra),
        ])
        assert result.returncode == 0, result.stderr
        assert "新增" in result.stdout

    def test_remove_file(self, tmp_path, input_dir):
        kb_dir = tmp_path / "kb"
        _run_cli([
            "build-sharded", "--kb-id", "kb-cli-test",
            "--input", str(input_dir), "--kb-dir", str(kb_dir),
        ])
        result = _run_cli([
            "remove-file", "--kb-id", "kb-cli-test",
            "--kb-dir", str(kb_dir), "--name", "civil.txt",
        ])
        assert result.returncode == 0, result.stderr
        assert "删除" in result.stdout


# ── SDK 集成测试 ────────────────────────────────────────────────

class TestSDKSharded:
    def test_build_and_match(self, tmp_path, input_dir):
        from coordmatch.sdk.python import CoordMatchClient

        kb_dir = tmp_path / "kb_sdk"
        with CoordMatchClient() as client:
            shard_ids = client.build_sharded("kb-sdk-test", input_dir, kb_dir)
            assert len(shard_ids) == 2

            count = client.load_knowledge_base(kb_dir)
            assert count == 2

            response = client.match_sharded("民事主体的人身权利", top_k=5)
            assert len(response.results) > 0
            for r in response.results:
                assert r.kb_id is not None

    def test_export_import_roundtrip(self, tmp_path, input_dir):
        from coordmatch.sdk.python import CoordMatchClient

        kb_dir = tmp_path / "kb_sdk_export"
        with CoordMatchClient() as client:
            client.build_sharded("kb-sdk-test", input_dir, kb_dir)

            ckb_path = tmp_path / "sdk_export.ckb"
            client.export_ckb(kb_dir, ckb_path, name="SDK Test", version="1.0.0")
            assert ckb_path.exists()

            import_dir = tmp_path / "sdk_imported"
            result = client.import_ckb(ckb_path, import_dir)
            assert result.success
            assert result.shard_count == 2

    def test_attach_shard(self, tmp_path, input_dir):
        from coordmatch.sdk.python import CoordMatchClient

        kb_dir = tmp_path / "kb_sdk_attach"
        with CoordMatchClient() as client:
            client.build_sharded("kb-sdk-test", input_dir, kb_dir)
            shard_dbs = sorted((kb_dir / "shards").glob("shard_*.db"))
            for db_path in shard_dbs:
                client.attach_shard(db_path, db_path.stem, "kb-sdk-test")

            response = client.match_sharded("违约责任", top_k=5)
            assert len(response.results) > 0

    def test_match_sharded_without_load_raises(self):
        from coordmatch.sdk.python import CoordMatchClient

        with CoordMatchClient() as client:
            with pytest.raises(RuntimeError, match="未加载"):
                client.match_sharded("测试")