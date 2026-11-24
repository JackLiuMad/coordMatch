"""L2.storage.store: 存储层 API（T5，M5 抽象化改造）。

M5 改造：Store 上帝类拆分为 3 个 SQLite 参考实现 + Store 门面。
  - SqliteEntryStoreReference: kb_entry 表（EntryStoreInterface）
  - SqliteInvertedIndexReference: seg_inverted 表（InvertedIndexInterface）
  - SqliteBloomIndexReference: ngram_signature + entry_char_set 表（BloomIndexInterface）
  - Store: 门面，组合 3 个子 store + ManifestStore 内部方法

向后兼容：Store 的所有方法签名不变，现有代码零改动。
"""

from __future__ import annotations
import json
import sqlite3

from .interfaces import (
    EntryStoreInterface,
    InvertedIndexInterface,
    BloomIndexInterface,
)


class SqliteEntryStoreReference(EntryStoreInterface):
    """知识库条目存储参考实现（SQLite）。"""

    def __init__(self, conn: sqlite3.Connection):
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
        file_id: str | None = None,
        shard_id: str | None = None,
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO kb_entry
            (entry_id, kb_id, content_text, content_raw, content_hash,
             norm_offset_map, coord_seq_ref, id_sequence,
             space_version, text_norm_version, permissions, quality_flag,
             file_id, shard_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry_id, kb_id, content_text, content_raw, content_hash,
                json.dumps(norm_offset_map, ensure_ascii=False),
                coord_seq_ref,
                json.dumps(id_sequence, ensure_ascii=False),
                space_version, text_norm_version,
                json.dumps(permissions, ensure_ascii=False) if permissions else None,
                quality_flag,
                file_id,
                shard_id,
            ),
        )

    def insert_kb_file(
        self,
        file_id: str,
        source_file: str,
        file_hash: str,
        file_size: int,
        entry_count: int,
        entry_range_start: int,
        entry_range_end: int,
        shard_id: str,
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO kb_file
            (file_id, source_file, file_hash, file_size,
             entry_count, entry_range_start, entry_range_end, shard_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (file_id, source_file, file_hash, file_size,
             entry_count, entry_range_start, entry_range_end, shard_id),
        )

    def get_kb_entry(self, entry_id: str) -> dict | None:
        cursor = self.conn.execute(
            "SELECT * FROM kb_entry WHERE entry_id = ?", (entry_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cursor.description]
        result = dict(zip(cols, row))
        if result.get("norm_offset_map"):
            result["norm_offset_map"] = json.loads(result["norm_offset_map"])
        if result.get("id_sequence"):
            result["id_sequence"] = json.loads(result["id_sequence"])
        if result.get("permissions"):
            result["permissions"] = json.loads(result["permissions"])
        return result


class SqliteInvertedIndexReference(InvertedIndexInterface):
    """分段倒排索引参考实现（SQLite）。"""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def insert_seg_inverted(
        self, seg_name: str, seg_code: str, entry_id: str, position: int,
    ) -> None:
        self.conn.execute(
            """INSERT OR IGNORE INTO seg_inverted
            (seg_name, seg_code, entry_id, position) VALUES (?, ?, ?, ?)""",
            (seg_name, seg_code, entry_id, position),
        )


class SqliteBloomIndexReference(BloomIndexInterface):
    """布隆索引参考实现（SQLite，ngram_signature + entry_char_set 表）。"""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def insert_ngram_signature(
        self, entry_id: str, n: int, sig_bitmap: bytes,
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO ngram_signature
            (entry_id, n, sig_bitmap) VALUES (?, ?, ?)""",
            (entry_id, n, sig_bitmap),
        )

    def insert_entry_char_set(self, entry_id: str, char: str) -> None:
        self.conn.execute(
            """INSERT OR IGNORE INTO entry_char_set
            (entry_id, char) VALUES (?, ?)""",
            (entry_id, char),
        )


class Store:
    """存储层门面（SQLite，向后兼容）。

    组合 3 个 SQLite 参考实现 + ManifestStore 内部方法。
    现有代码通过 Store 访问，M5 改造后也可直接使用各子 store。
    """

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self._entry_store = SqliteEntryStoreReference(conn)
        self._inverted_index = SqliteInvertedIndexReference(conn)
        self._bloom_index = SqliteBloomIndexReference(conn)

    @property
    def entry_store(self) -> SqliteEntryStoreReference:
        return self._entry_store

    @property
    def inverted_index(self) -> SqliteInvertedIndexReference:
        return self._inverted_index

    @property
    def bloom_index(self) -> SqliteBloomIndexReference:
        return self._bloom_index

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
        file_id: str | None = None,
        shard_id: str | None = None,
    ) -> None:
        return self._entry_store.insert_kb_entry(
            entry_id, kb_id, content_text, content_raw, content_hash,
            norm_offset_map, coord_seq_ref, id_sequence,
            space_version, text_norm_version, permissions, quality_flag,
            file_id, shard_id,
        )

    def insert_kb_file(
        self,
        file_id: str,
        source_file: str,
        file_hash: str,
        file_size: int,
        entry_count: int,
        entry_range_start: int,
        entry_range_end: int,
        shard_id: str,
    ) -> None:
        return self._entry_store.insert_kb_file(
            file_id, source_file, file_hash, file_size,
            entry_count, entry_range_start, entry_range_end, shard_id,
        )

    def insert_seg_inverted(
        self, seg_name: str, seg_code: str, entry_id: str, position: int,
    ) -> None:
        return self._inverted_index.insert_seg_inverted(
            seg_name, seg_code, entry_id, position,
        )

    def insert_ngram_signature(
        self, entry_id: str, n: int, sig_bitmap: bytes,
    ) -> None:
        return self._bloom_index.insert_ngram_signature(
            entry_id, n, sig_bitmap,
        )

    def insert_entry_char_set(self, entry_id: str, char: str) -> None:
        return self._bloom_index.insert_entry_char_set(entry_id, char)

    def insert_version_manifest(
        self,
        space_version: str,
        text_norm_version: str,
        coord_hash: str,
        feature_hash: str,
        id_hash: str,
        source_hash: str,
        generated_by: str = "",
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO version_manifest
            (space_version, text_norm_version, coord_table_hash,
             feature_table_hash, id_table_hash, source_data_hash, generated_by)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (space_version, text_norm_version, coord_hash,
             feature_hash, id_hash, source_hash, generated_by),
        )

    def get_kb_entry(self, entry_id: str) -> dict | None:
        return self._entry_store.get_kb_entry(entry_id)

    def commit(self) -> None:
        self.conn.commit()