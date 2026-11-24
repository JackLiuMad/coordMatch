"""CKBExporter：导出多分片 .ckb 包。

.ckb 格式 v2.0（ZIP 归档）：
    my-kb-v1.0.0.ckb
    ├── catalog.json
    ├── coord_space_fingerprint.json
    └── shards/
        ├── shard_0001.db
        ├── shard_0002.db
        └── ...

向后兼容 v1.0（单 knowledge.db）：
    导入时自动转换为单分片 shards/shard_0001.db
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import zipfile
from pathlib import Path

from ..core.config import get_data_dir
from ..core.utils import sha256_file
from .catalog import Catalog, CatalogShard


def _vacuum_db_to_temp(src_path: Path) -> tuple[Path, str, int]:
    """复制 .db 到临时文件并执行 VACUUM + journal_mode=DELETE。

    确保导出的 .db 文件无 WAL 残留和碎片，跨平台 bit-level 一致。

    Returns:
        (临时文件路径, sha256, 文件大小)
    """
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".db")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    shutil.copy2(src_path, tmp_path)

    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("VACUUM;")
    conn.close()

    db_hash = sha256_file(tmp_path)
    db_size = tmp_path.stat().st_size
    return tmp_path, db_hash, db_size


def _build_coord_space_fingerprint(data_dir: Path) -> dict:
    """构建坐标空间指纹。"""
    import csv as csv_mod

    coord_path = data_dir / "char_coordinate.csv"
    feat_path = data_dir / "char_features.csv"
    id_path = data_dir / "char_id_map.csv"

    total_chars = 0
    unique_ids = 0
    with open(id_path, "r", encoding="utf-8") as f:
        for row in csv_mod.DictReader(f):
            total_chars += 1
            if row.get("coord_id"):
                unique_ids += 1

    return {
        "space_version": "v1.0",
        "coord_table_sha256": sha256_file(coord_path),
        "feature_table_sha256": sha256_file(feat_path),
        "id_table_sha256": sha256_file(id_path),
        "origin_char": "零",
        "active_dims": 64,
        "coord_full_dim": 192,
        "block_weights": {"g": 0.05, "p": 0.05, "r": 0.10, "s": 0.25},
        "seg_offsets": {"G": [0, 2], "P": [2, 4], "R": [4, 7], "S": [7, 13], "L": [13, 17], "C": [17, 21]},
        "s_segment_chars": 6,
        "id_total_length": 21,
        "total_chars": total_chars,
        "unique_ids": unique_ids,
    }


class CKBExporter:
    """CKB 包导出器。"""

    @staticmethod
    def export(
        kb_dir: Path,
        output_path: Path,
        name: str = "",
        version: str = "1.0.0",
        description: str = "",
        author: str = "",
        data_dir: Path | None = None,
    ) -> Path:
        """从知识库目录导出 .ckb 包。

        Args:
            kb_dir: 知识库目录（含 catalog.json + shards/）。
            output_path: 输出 .ckb 文件路径。
            name: 知识库名称。
            version: 语义化版本号。
            description: 描述。
            author: 作者。
            data_dir: 坐标数据目录（用于生成指纹）。

        Returns:
            .ckb 文件路径。
        """
        kb_dir = Path(kb_dir)
        output_path = Path(output_path)
        data_dir = data_dir or get_data_dir()

        catalog = Catalog.load(kb_dir / "catalog.json")
        if name:
            catalog.name = name
        if version:
            catalog.version = version
        if description:
            catalog.description = description
        if author:
            catalog.author = author

        fingerprint = _build_coord_space_fingerprint(data_dir)
        catalog.coord_space_fingerprint = fingerprint
        catalog.created_at = Catalog.now_iso()

        shards_dir = kb_dir / "shards"
        shard_files = sorted(shards_dir.glob("shard_*.db"))

        temp_paths: list[Path] = []
        try:
            for shard_file in shard_files:
                tmp_path, db_hash, db_size = _vacuum_db_to_temp(shard_file)
                temp_paths.append(tmp_path)
                for s in catalog.shards:
                    if s.shard_id == shard_file.stem:
                        s.db_sha256 = db_hash
                        s.db_size_bytes = db_size

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "catalog.json",
                    json.dumps(catalog.to_dict(), ensure_ascii=False, indent=2),
                )
                zf.writestr(
                    "coord_space_fingerprint.json",
                    json.dumps(fingerprint, ensure_ascii=False, indent=2),
                )

                for shard_file, tmp_path in zip(shard_files, temp_paths):
                    zf.write(tmp_path, f"shards/{shard_file.name}")
        finally:
            for tmp_path in temp_paths:
                try:
                    tmp_path.unlink(missing_ok=True)
                except PermissionError:
                    pass

        return output_path

    @staticmethod
    def export_single_db(
        db_path: Path,
        output_path: Path,
        name: str = "",
        version: str = "1.0.0",
        description: str = "",
        author: str = "",
        kb_id: str = "",
        data_dir: Path | None = None,
    ) -> Path:
        """从单个 .db 文件导出 .ckb 包（v1.0 兼容模式）。

        将单个 .db 包装为单分片 .ckb 包。
        """
        db_path = Path(db_path)
        output_path = Path(output_path)
        data_dir = data_dir or get_data_dir()

        conn = sqlite3.connect(str(db_path))
        entry_count = conn.execute("SELECT COUNT(*) FROM kb_entry").fetchone()[0]
        actual_kb_id = kb_id
        if not actual_kb_id:
            row = conn.execute("SELECT DISTINCT kb_id FROM kb_entry LIMIT 1").fetchone()
            actual_kb_id = row[0] if row else "kb-unknown"
        conn.close()

        tmp_path, db_hash, db_size = _vacuum_db_to_temp(db_path)

        try:
            now = Catalog.now_iso()
            fingerprint = _build_coord_space_fingerprint(data_dir)

            catalog = Catalog(
                ckb_format_version="2.0",
                kb_id=actual_kb_id,
                name=name or actual_kb_id,
                version=version,
                description=description,
                author=author,
                created_at=now,
                space_version="v1.0",
                text_norm_version="tn-v1.0",
                total_entry_count=entry_count,
                shard_count=1,
                shards=[CatalogShard(
                    shard_id="shard_0001",
                    filename="shards/shard_0001.db",
                    db_sha256=db_hash,
                    db_size_bytes=db_size,
                    entry_count=entry_count,
                    source_files=[],
                    created_at=now,
                )],
                files=[],
                coord_space_fingerprint=fingerprint,
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "catalog.json",
                    json.dumps(catalog.to_dict(), ensure_ascii=False, indent=2),
                )
                zf.writestr(
                    "coord_space_fingerprint.json",
                    json.dumps(fingerprint, ensure_ascii=False, indent=2),
                )
                zf.write(tmp_path, "shards/shard_0001.db")
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except PermissionError:
                pass

        return output_path