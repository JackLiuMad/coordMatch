"""L1.storage.schema: SQLite 建表脚本（T5）。

方案 §3.3% 的 5 张表，PG → SQLite 类型映射：
  TEXT[] → TEXT (JSON 编码)
  JSONB  → TEXT (JSON 编码)
  BIT VARYING(1024) → BLOB
  TIMESTAMP → TEXT (ISO 格式)
  NOW() → CURRENT_TIMESTAMP
"""

from __future__ import annotations
import sqlite3
from pathlib import Path


SCHEMA_SQL = """
-- kb_entry: 知识库条目
CREATE TABLE IF NOT EXISTS kb_entry (
    entry_id          TEXT PRIMARY KEY,
    kb_id             TEXT NOT NULL,
    content_text      TEXT NOT NULL,
    content_raw       TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    norm_offset_map   TEXT NOT NULL,
    coord_seq_ref     TEXT NOT NULL,
    id_sequence       TEXT NOT NULL,
    space_version     TEXT NOT NULL,
    text_norm_version TEXT NOT NULL,
    permissions       TEXT,
    quality_flag      TEXT DEFAULT 'normal',
    created_at        TEXT DEFAULT (datetime('now')),
    file_id           TEXT,
    shard_id          TEXT
);
CREATE INDEX IF NOT EXISTS idx_kb_id ON kb_entry(kb_id);
CREATE INDEX IF NOT EXISTS idx_version ON kb_entry(space_version, text_norm_version);

-- kb_file: 文件级元数据（分片管理）
CREATE TABLE IF NOT EXISTS kb_file (
    file_id           TEXT PRIMARY KEY,
    source_file       TEXT NOT NULL,
    file_hash         TEXT NOT NULL,
    file_size         INTEGER NOT NULL,
    entry_count       INTEGER NOT NULL,
    entry_range_start INTEGER NOT NULL DEFAULT 0,
    entry_range_end   INTEGER NOT NULL DEFAULT 0,
    shard_id          TEXT NOT NULL,
    indexed_at        TEXT DEFAULT (datetime('now'))
);

-- seg_inverted: 分段倒排索引
CREATE TABLE IF NOT EXISTS seg_inverted (
    seg_name   TEXT NOT NULL,
    seg_code   TEXT NOT NULL,
    entry_id   TEXT NOT NULL,
    position   INTEGER NOT NULL,
    PRIMARY KEY (seg_name, seg_code, entry_id, position)
);
CREATE INDEX IF NOT EXISTS idx_seg_lookup ON seg_inverted(seg_name, seg_code);
CREATE INDEX IF NOT EXISTS idx_seg_entry ON seg_inverted(entry_id);

-- ngram_signature: n-gram 签名（位图存 BLOB）
CREATE TABLE IF NOT EXISTS ngram_signature (
    entry_id   TEXT NOT NULL,
    n          INTEGER NOT NULL,
    sig_bitmap  BLOB NOT NULL,
    PRIMARY KEY (entry_id, n)
);

-- entry_char_set: 条目用字集合（增量更新 L2 反向索引）
CREATE TABLE IF NOT EXISTS entry_char_set (
    entry_id   TEXT NOT NULL,
    char       TEXT NOT NULL,
    PRIMARY KEY (entry_id, char)
);
CREATE INDEX IF NOT EXISTS idx_entry_char ON entry_char_set(char);

-- version_manifest: 版本清单
CREATE TABLE IF NOT EXISTS version_manifest (
    space_version     TEXT PRIMARY KEY,
    text_norm_version TEXT NOT NULL,
    coord_table_hash  TEXT NOT NULL,
    feature_table_hash TEXT NOT NULL,
    id_table_hash     TEXT NOT NULL,
    source_data_hash  TEXT NOT NULL,
    generated_at      TEXT DEFAULT (datetime('now')),
    generated_by      TEXT
);
"""


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """确保 kb_entry 表有 file_id / shard_id 列（向后兼容旧 .db）。"""
    cursor = conn.execute("PRAGMA table_info(kb_entry)")
    existing = {row[1] for row in cursor.fetchall()}
    if "file_id" not in existing:
        conn.execute("ALTER TABLE kb_entry ADD COLUMN file_id TEXT")
    if "shard_id" not in existing:
        conn.execute("ALTER TABLE kb_entry ADD COLUMN shard_id TEXT")


def init_db(db_path: str | Path, check_same_thread: bool = True) -> sqlite3.Connection:
    """初始化 SQLite 数据库，创建所有表。"""
    conn = sqlite3.connect(str(db_path), check_same_thread=check_same_thread)
    conn.executescript(SCHEMA_SQL)
    _ensure_columns(conn)
    conn.commit()
    return conn


def get_schema_version(conn: sqlite3.Connection) -> str:
    """获取 schema 版本（通过检查表是否存在）。"""
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='kb_entry'"
    )
    if cursor.fetchone() is None:
        return "none"
    return "v1.0"