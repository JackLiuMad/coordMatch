"""PostgreSQL 建表脚本（M6 生产选项）。

与 SQLite schema 对应，类型映射：
  TEXT    → TEXT
  BLOB    → BYTEA
  INTEGER → INTEGER
  datetime('now') → NOW()
"""

from __future__ import annotations

PG_SCHEMA_SQL = """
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
    created_at        TIMESTAMP DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_kb_id ON kb_entry(kb_id);
CREATE INDEX IF NOT EXISTS idx_version ON kb_entry(space_version, text_norm_version);

CREATE TABLE IF NOT EXISTS seg_inverted (
    seg_name   TEXT NOT NULL,
    seg_code   TEXT NOT NULL,
    entry_id   TEXT NOT NULL,
    position   INTEGER NOT NULL,
    PRIMARY KEY (seg_name, seg_code, entry_id, position)
);
CREATE INDEX IF NOT EXISTS idx_seg_lookup ON seg_inverted(seg_name, seg_code);
CREATE INDEX IF NOT EXISTS idx_seg_entry ON seg_inverted(entry_id);

CREATE TABLE IF NOT EXISTS ngram_signature (
    entry_id   TEXT NOT NULL,
    n          INTEGER NOT NULL,
    sig_bitmap  BYTEA NOT NULL,
    PRIMARY KEY (entry_id, n)
);

CREATE TABLE IF NOT EXISTS entry_char_set (
    entry_id   TEXT NOT NULL,
    char       TEXT NOT NULL,
    PRIMARY KEY (entry_id, char)
);
CREATE INDEX IF NOT EXISTS idx_entry_char ON entry_char_set(char);

CREATE TABLE IF NOT EXISTS version_manifest (
    space_version     TEXT PRIMARY KEY,
    text_norm_version TEXT NOT NULL,
    coord_table_hash  TEXT NOT NULL,
    feature_table_hash TEXT NOT NULL,
    id_table_hash     TEXT NOT NULL,
    source_data_hash  TEXT NOT NULL,
    generated_at      TIMESTAMP DEFAULT NOW(),
    generated_by      TEXT
);
"""


def init_pg_db(conn) -> None:
    """初始化 PostgreSQL 数据库，创建所有表。

    Args:
        conn: psycopg2 connection 对象。
    """
    with conn.cursor() as cur:
        cur.execute(PG_SCHEMA_SQL)
    conn.commit()