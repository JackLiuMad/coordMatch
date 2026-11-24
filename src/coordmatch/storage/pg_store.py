"""PostgreSQL 存储实现（M6 生产选项）。

实现 EntryStoreInterface + InvertedIndexInterface + BloomIndexInterface。
使用 psycopg2 连接 PostgreSQL，适合生产大并发场景。

用法:
    import psycopg2
    from coordmatch.storage.pg_schema import init_pg_db
    from coordmatch.storage.pg_store import PostgresEntryStore

    conn = psycopg2.connect("postgresql://user:pass@localhost/dbname")
    init_pg_db(conn)
    store = PostgresEntryStore(conn)
"""

from __future__ import annotations
import json
from typing import Any

from .interfaces import (
    EntryStoreInterface,
    InvertedIndexInterface,
    BloomIndexInterface,
)


class PostgresEntryStore(EntryStoreInterface):
    """知识库条目存储 PostgreSQL 实现（生产选项）。"""

    def __init__(self, conn: Any):
        self.conn = conn

    def insert_kb_entry(
        self,
        entry_id: str,
        kb_id: str,
        content_text: str,
        content_raw: str,
        content_hash: str,
        norm_offset_map: list[dict],
        coord_seq_ref: str,
        id_sequence: list[str],
        space_version: str,
        text_norm_version: str,
        permissions: dict | None = None,
        quality_flag: str = "normal",
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """INSERT INTO kb_entry
                (entry_id, kb_id, content_text, content_raw, content_hash,
                 norm_offset_map, coord_seq_ref, id_sequence,
                 space_version, text_norm_version, permissions, quality_flag)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (entry_id) DO UPDATE SET
                    kb_id = EXCLUDED.kb_id,
                    content_text = EXCLUDED.content_text,
                    content_raw = EXCLUDED.content_raw,
                    content_hash = EXCLUDED.content_hash,
                    norm_offset_map = EXCLUDED.norm_offset_map,
                    coord_seq_ref = EXCLUDED.coord_seq_ref,
                    id_sequence = EXCLUDED.id_sequence,
                    space_version = EXCLUDED.space_version,
                    text_norm_version = EXCLUDED.text_norm_version,
                    permissions = EXCLUDED.permissions,
                    quality_flag = EXCLUDED.quality_flag""",
                (
                    entry_id, kb_id, content_text, content_raw, content_hash,
                    json.dumps(norm_offset_map, ensure_ascii=False),
                    coord_seq_ref,
                    json.dumps(id_sequence, ensure_ascii=False),
                    space_version, text_norm_version,
                    json.dumps(permissions, ensure_ascii=False) if permissions else None,
                    quality_flag,
                ),
            )

    def get_kb_entry(self, entry_id: str) -> dict | None:
        with self.conn.cursor() as cur:
            cur.execute(
                """SELECT entry_id, kb_id, content_text, content_raw, content_hash,
                          norm_offset_map, coord_seq_ref, id_sequence,
                          space_version, text_norm_version, permissions, quality_flag
                   FROM kb_entry WHERE entry_id = %s""",
                (entry_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        cols = [
            "entry_id", "kb_id", "content_text", "content_raw", "content_hash",
            "norm_offset_map", "coord_seq_ref", "id_sequence",
            "space_version", "text_norm_version", "permissions", "quality_flag",
        ]
        result = dict(zip(cols, row))
        if result.get("norm_offset_map"):
            result["norm_offset_map"] = json.loads(result["norm_offset_map"])
        if result.get("id_sequence"):
            result["id_sequence"] = json.loads(result["id_sequence"])
        if result.get("permissions"):
            result["permissions"] = json.loads(result["permissions"])
        return result

    def commit(self) -> None:
        self.conn.commit()


class PostgresInvertedIndex(InvertedIndexInterface):
    """分段倒排索引 PostgreSQL 实现（生产选项）。"""

    def __init__(self, conn: Any):
        self.conn = conn

    def insert_seg_inverted(
        self, seg_name: str, seg_code: str, entry_id: str, position: int,
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """INSERT INTO seg_inverted
                (seg_name, seg_code, entry_id, position)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT DO NOTHING""",
                (seg_name, seg_code, entry_id, position),
            )

    def commit(self) -> None:
        self.conn.commit()


class PostgresBloomIndex(BloomIndexInterface):
    """布隆索引 PostgreSQL 实现（生产选项）。"""

    def __init__(self, conn: Any):
        self.conn = conn

    def insert_ngram_signature(
        self, entry_id: str, n: int, sig_bitmap: bytes,
    ) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """INSERT INTO ngram_signature
                (entry_id, n, sig_bitmap)
                VALUES (%s, %s, %s)
                ON CONFLICT (entry_id, n) DO UPDATE SET
                    sig_bitmap = EXCLUDED.sig_bitmap""",
                (entry_id, n, sig_bitmap),
            )

    def insert_entry_char_set(self, entry_id: str, char: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """INSERT INTO entry_char_set
                (entry_id, char)
                VALUES (%s, %s)
                ON CONFLICT DO NOTHING""",
                (entry_id, char),
            )
    def commit(self) -> None:
        self.conn.commit()