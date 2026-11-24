"""CKBImporter：导入多分片 .ckb 包。

支持 v2.0（catalog.json + shards/）和 v1.0（单 knowledge.db）格式。
导入时执行坐标空间兼容性校验（分级警告）。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ..core.config import get_data_dir
from ..core.utils import sha256_file
from .catalog import Catalog, CatalogShard



@dataclass
class CompatibilityResult:
    """兼容性校验结果。"""
    compatible: bool
    errors: list[str]
    warnings: list[str]


@dataclass
class CKBImportResult:
    """导入结果。"""
    success: bool
    output_db_dir: Path
    shard_count: int
    entry_count: int
    warnings: list[str]


class CKBImporter:
    """CKB 包导入器。"""

    @staticmethod
    def check_compatibility(
        ckb_path: Path,
        data_dir: Path | None = None,
    ) -> CompatibilityResult:
        """校验 CKB 包与本地坐标空间的兼容性（不实际导入）。

        校验规则（分级）：
        - 结构性参数不匹配 → 拒绝（硬）
        - 数据内容哈希不匹配 → 警告（黄）
        - space_version major 不匹配 → 拒绝（硬）
        - space_version minor/patch 不匹配 → 警告（黄）
        """
        data_dir = data_dir or get_data_dir()
        errors: list[str] = []
        warnings: list[str] = []

        with zipfile.ZipFile(ckb_path, "r") as zf:
            names = zf.namelist()

            if "catalog.json" in names:
                catalog_data = json.loads(zf.read("catalog.json"))
                fingerprint = catalog_data.get("coord_space_fingerprint", {})
            elif "manifest.json" in names:
                manifest = json.loads(zf.read("manifest.json"))
                fingerprint = manifest.get("coord_space_fingerprint", {})
            else:
                return CompatibilityResult(
                    compatible=False,
                    errors=["CKB 包缺少 catalog.json 或 manifest.json"],
                    warnings=[],
                )

            if "coord_space_fingerprint.json" in names:
                fingerprint = json.loads(zf.read("coord_space_fingerprint.json"))

        local_coord_path = data_dir / "char_coordinate.csv"
        local_feat_path = data_dir / "char_features.csv"
        local_id_path = data_dir / "char_id_map.csv"

        local_coord_hash = sha256_file(local_coord_path) if local_coord_path.exists() else ""
        local_feat_hash = sha256_file(local_feat_path) if local_feat_path.exists() else ""
        local_id_hash = sha256_file(local_id_path) if local_id_path.exists() else ""

        coord_dim = fingerprint.get("coord_full_dim", 192)
        if coord_dim != 192:
            errors.append(f"coord_full_dim 不匹配: 包内 {coord_dim}, 本地 192")

        active_dims = fingerprint.get("active_dims", 64)
        if active_dims != 64:
            errors.append(f"active_dims 不匹配: 包内 {active_dims}, 本地 64")

        id_total = fingerprint.get("id_total_length", 21)
        if id_total != 21:
            errors.append(f"id_total_length 不匹配: 包内 {id_total}, 本地 21")

        s_chars = fingerprint.get("s_segment_chars", 6)
        if s_chars != 6:
            errors.append(f"s_segment_chars 不匹配: 包内 {s_chars}, 本地 6")

        pkg_space_version = fingerprint.get("space_version", "v1.0")
        pkg_major = pkg_space_version.split(".")[0]
        local_major = "v1"
        if pkg_major != local_major:
            errors.append(
                f"space_version major 不兼容: 包内 {pkg_space_version}, 本地 v1.x"
            )

        pkg_coord_hash = fingerprint.get("coord_table_sha256", "")
        if pkg_coord_hash and pkg_coord_hash != local_coord_hash:
            warnings.append(
                f"coord_table_sha256 不一致: 包内 {pkg_coord_hash[:16]}..., "
                f"本地 {local_coord_hash[:16]}... "
                f"（可能新增生僻字，匹配精度可能微小偏移）"
            )

        pkg_feat_hash = fingerprint.get("feature_table_sha256", "")
        if pkg_feat_hash and pkg_feat_hash != local_feat_hash:
            warnings.append("feature_table_sha256 不一致（可能新增特征，允许加载）")

        pkg_id_hash = fingerprint.get("id_table_sha256", "")
        if pkg_id_hash and pkg_id_hash != local_id_hash:
            warnings.append("id_table_sha256 不一致（可能新增字ID映射，允许加载）")

        return CompatibilityResult(
            compatible=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def import_(
        ckb_path: Path,
        output_kb_dir: Path,
        data_dir: Path | None = None,
    ) -> CKBImportResult:
        """导入 CKB 包到知识库目录。

        Args:
            ckb_path: .ckb 文件路径。
            output_kb_dir: 输出知识库目录（catalog.json + shards/）。
            data_dir: 坐标数据目录（用于兼容性校验）。

        Returns:
            导入结果。
        """
        ckb_path = Path(ckb_path)
        output_kb_dir = Path(output_kb_dir)
        data_dir = data_dir or get_data_dir()

        compat = CKBImporter.check_compatibility(ckb_path, data_dir)
        if not compat.compatible:
            return CKBImportResult(
                success=False,
                output_db_dir=output_kb_dir,
                shard_count=0,
                entry_count=0,
                warnings=compat.errors,
            )

        for w in compat.warnings:
            logging.warning(f"⚠ 警告: {w}")

        output_kb_dir.mkdir(parents=True, exist_ok=True)
        shards_dir = output_kb_dir / "shards"
        shards_dir.mkdir(exist_ok=True)

        with zipfile.ZipFile(ckb_path, "r") as zf:
            names = zf.namelist()

            if "catalog.json" in names:
                catalog_data = json.loads(zf.read("catalog.json"))
                catalog = Catalog.from_dict(catalog_data)
                zf.extract("catalog.json", output_kb_dir)

                for shard_meta in catalog.shards:
                    shard_filename = shard_meta.filename
                    if shard_filename in names:
                        zf.extract(shard_filename, output_kb_dir)

                return CKBImportResult(
                    success=True,
                    output_db_dir=output_kb_dir,
                    shard_count=catalog.shard_count,
                    entry_count=catalog.total_entry_count,
                    warnings=compat.warnings,
                )

            elif "manifest.json" in names:
                manifest = json.loads(zf.read("manifest.json"))

                if "knowledge.db" in names:
                    db_data = zf.read("knowledge.db")
                    db_path = shards_dir / "shard_0001.db"
                    with open(db_path, "wb") as f:
                        f.write(db_data)

                    now = Catalog.now_iso()
                    db_hash = sha256_file(db_path)
                    db_size = db_path.stat().st_size

                    conn = sqlite3.connect(str(db_path))
                    entry_count = conn.execute("SELECT COUNT(*) FROM kb_entry").fetchone()[0]
                    conn.close()

                    catalog = Catalog(
                        ckb_format_version="2.0",
                        kb_id=manifest.get("kb_id", ""),
                        name=manifest.get("name", ""),
                        version=manifest.get("version", "1.0.0"),
                        description=manifest.get("description", ""),
                        author=manifest.get("author", ""),
                        created_at=now,
                        space_version=manifest.get("space_version", "v1.0"),
                        text_norm_version=manifest.get("text_norm_version", "tn-v1.0"),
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
                        coord_space_fingerprint=manifest.get("coord_space_fingerprint", {}),
                    )
                    catalog.save(output_kb_dir / "catalog.json")

                    return CKBImportResult(
                        success=True,
                        output_db_dir=output_kb_dir,
                        shard_count=1,
                        entry_count=entry_count,
                        warnings=compat.warnings,
                    )

            return CKBImportResult(
                success=False,
                output_db_dir=output_kb_dir,
                shard_count=0,
                entry_count=0,
                warnings=["CKB 包格式无法识别"],
            )

    @staticmethod
    def import_from_url(
        url: str,
        output_kb_dir: Path,
        data_dir: Path | None = None,
    ) -> CKBImportResult:
        """从 URL 拉取并导入 CKB 包。

        用 urllib.request 下载到临时文件，再调用 import_()。
        """
        import urllib.request

        output_kb_dir = Path(output_kb_dir)

        with tempfile.NamedTemporaryFile(suffix=".ckb", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            urllib.request.urlretrieve(url, str(tmp_path))
            return CKBImporter.import_(tmp_path, output_kb_dir, data_dir)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()