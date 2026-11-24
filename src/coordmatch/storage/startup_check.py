"""L1.storage.startup_check: 启动校验（T5）。

校验三表（char_coordinate / char_features / char_id_map）版本一致性。
任一校验失败 → 拒绝启动。
"""

from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from dataclasses import dataclass

from ..core.utils import sha256_file


@dataclass(frozen=True)
class StartupCheckResult:
    passed: bool
    errors: list[str]
    coord_hash: str
    feature_hash: str
    id_hash: str


def startup_check(
    data_dir: Path,
    manifest_path: Path,
    db_conn: sqlite3.Connection | None = None,
) -> StartupCheckResult:
    """启动校验：三表 SHA256 + version_manifest 一致性。

    校验项：
      1. char_coordinate.csv / char_features.csv / char_id_map.csv 存在
      2. SHA256 与 version_manifest.json 中记录一致
      3. DB 中 version_manifest 表与文件一致（若提供 db_conn）
    """
    errors: list[str] = []

    coord_path = data_dir / "char_coordinate.csv"
    feat_path = data_dir / "char_features.csv"
    id_path = data_dir / "char_id_map.csv"

    for p in [coord_path, feat_path, id_path]:
        if not p.exists():
            errors.append(f"文件不存在: {p}")

    if errors:
        return StartupCheckResult(False, errors, "", "", "")

    coord_hash = sha256_file(coord_path)
    feat_hash = sha256_file(feat_path)
    id_hash = sha256_file(id_path)

    if not manifest_path.exists():
        errors.append(f"version_manifest 不存在: {manifest_path}")
        return StartupCheckResult(False, errors, coord_hash, feat_hash, id_hash)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    expected = manifest.get("data_files", {})
    if expected.get("char_coordinate", {}).get("sha256") != coord_hash:
        errors.append("char_coordinate.csv SHA256 不匹配")
    if expected.get("char_features", {}).get("sha256") != feat_hash:
        errors.append("char_features.csv SHA256 不匹配")
    if expected.get("char_id_map", {}).get("sha256") != id_hash:
        errors.append("char_id_map.csv SHA256 不匹配")

    if db_conn is not None:
        cursor = db_conn.execute(
            "SELECT space_version, coord_table_hash, feature_table_hash, "
            "id_table_hash FROM version_manifest WHERE space_version = ?",
            (manifest.get("space_version", ""),),
        )
        row = cursor.fetchone()
        if row is None:
            errors.append("DB 中无对应 space_version 记录")
        else:
            _, db_coord, db_feat, db_id = row
            if db_coord != coord_hash:
                errors.append("DB coord_hash 不匹配")
            if db_feat != feat_hash:
                errors.append("DB feature_hash 不匹配")
            if db_id != id_hash:
                errors.append("DB id_hash 不匹配")

    return StartupCheckResult(len(errors) == 0, errors, coord_hash, feat_hash, id_hash)