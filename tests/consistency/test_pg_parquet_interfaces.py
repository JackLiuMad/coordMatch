"""M6 PG/Parquet 接口契约测试。

验证 PostgreSQL 和 Parquet 实现满足接口契约。
依赖 psycopg2 / pyarrow，未安装时自动跳过。
"""

from __future__ import annotations

import json
import pytest

from coordmatch.storage.interfaces import (
    EntryStoreInterface,
    InvertedIndexInterface,
    BloomIndexInterface,
    SeqStoreInterface,
    CoordinateStoreInterface,
)


psycopg2 = pytest.importorskip("psycopg2")
pyarrow = pytest.importorskip("pyarrow")


from coordmatch.storage.pg_store import (
    PostgresEntryStore,
    PostgresInvertedIndex,
    PostgresBloomIndex,
)
from coordmatch.storage.parquet_store import (
    ParquetCoordinateStore,
    ParquetSeqStore,
)


def _pg_conn():
    """创建 PG 连接（需要本地 PostgreSQL，测试环境无则跳过）。"""
    try:
        import psycopg2
        from coordmatch.storage.pg_schema import init_pg_db
        conn = psycopg2.connect(
            "postgresql://postgres:test@localhost:5432/coordmatch_test"
        )
        init_pg_db(conn)
        return conn
    except Exception:
        pytest.skip("PostgreSQL not available")


@pytest.fixture
def pg_conn():
    conn = _pg_conn()
    yield conn
    with conn.cursor() as cur:
        cur.execute("DELETE FROM kb_entry")
        cur.execute("DELETE FROM seg_inverted")
        cur.execute("DELETE FROM ngram_signature")
        cur.execute("DELETE FROM entry_char_set")
    conn.commit()
    conn.close()


class TestPostgresEntryStore:
    """PostgresEntryStore 契约测试。"""

    def test_inherits_interface(self):
        assert issubclass(PostgresEntryStore, EntryStoreInterface)

    def test_insert_and_get(self, pg_conn):
        store = PostgresEntryStore(pg_conn)
        store.insert_kb_entry(
            entry_id="e1", kb_id="kb1",
            content_text="测试", content_raw="测试",
            content_hash="x" * 64, norm_offset_map=[],
            coord_seq_ref="doc:1", id_sequence=["0" * 21],
            space_version="v1.0", text_norm_version="tn-v1.0",
        )
        pg_conn.commit()
        result = store.get_kb_entry("e1")
        assert result is not None
        assert result["entry_id"] == "e1"
        assert result["id_sequence"] == ["0" * 21]

    def test_get_nonexistent(self, pg_conn):
        store = PostgresEntryStore(pg_conn)
        assert store.get_kb_entry("nonexistent") is None


class TestPostgresInvertedIndex:
    """PostgresInvertedIndex 契约测试。"""

    def test_inherits_interface(self):
        assert issubclass(PostgresInvertedIndex, InvertedIndexInterface)

    def test_insert(self, pg_conn):
        idx = PostgresInvertedIndex(pg_conn)
        idx.insert_seg_inverted("S", "AAAAAA", "e1", 0)
        pg_conn.commit()
        with pg_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM seg_inverted WHERE entry_id = %s", ("e1",))
            assert cur.fetchone() is not None


class TestPostgresBloomIndex:
    """PostgresBloomIndex 契约测试。"""

    def test_inherits_interface(self):
        assert issubclass(PostgresBloomIndex, BloomIndexInterface)

    def test_insert_ngram_signature(self, pg_conn):
        bloom = PostgresBloomIndex(pg_conn)
        bloom.insert_ngram_signature("e1", 2, b"\x01\x02\x03")
        pg_conn.commit()
        with pg_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM ngram_signature WHERE entry_id = %s", ("e1",))
            assert cur.fetchone() is not None

    def test_insert_entry_char_set(self, pg_conn):
        bloom = PostgresBloomIndex(pg_conn)
        bloom.insert_entry_char_set("e1", "测")
        pg_conn.commit()
        with pg_conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM entry_char_set WHERE entry_id = %s AND char = %s",
                ("e1", "测"),
            )
            assert cur.fetchone() is not None


class TestParquetCoordinateStore:
    """ParquetCoordinateStore 契约测试。"""

    def test_inherits_interface(self):
        assert issubclass(ParquetCoordinateStore, CoordinateStoreInterface)

    def test_get_coordinate_and_id(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        coord_path = tmp_path / "coord.parquet"
        id_path = tmp_path / "id.parquet"

        coord_table = pa.table({
            "char": pa.array(["甲", "乙"]),
            "coord_full": pa.array(["1.0;2.0;3.0", "4.0;5.0;6.0"]),
        })
        pq.write_table(coord_table, coord_path)

        id_table = pa.table({
            "char": pa.array(["甲", "乙"]),
            "coord_id": pa.array(["ID001", "ID002"]),
        })
        pq.write_table(id_table, id_path)

        store = ParquetCoordinateStore(coord_path, id_path)
        coord = store.get_coordinate("甲")
        assert coord is not None
        assert len(coord) == 3
        assert store.get_id("甲") == "ID001"
        assert store.get_id("nonexistent") == ""


class TestParquetSeqStore:
    """ParquetSeqStore 契约测试。"""

    def test_inherits_interface(self):
        assert issubclass(ParquetSeqStore, SeqStoreInterface)

    def test_write_and_get(self, tmp_path):
        seq_path = tmp_path / "seq.parquet"
        store = ParquetSeqStore(seq_path)
        store.write("e1", ["id1", "id2", "id3"])
        assert store.get("e1") == ["id1", "id2", "id3"]

    def test_get_nonexistent(self, tmp_path):
        seq_path = tmp_path / "seq.parquet"
        store = ParquetSeqStore(seq_path)
        assert store.get("nonexistent") == []

    def test_persistence(self, tmp_path):
        seq_path = tmp_path / "seq.parquet"
        store1 = ParquetSeqStore(seq_path)
        store1.write("e1", ["id1", "id2"])
        store2 = ParquetSeqStore(seq_path)
        assert store2.get("e1") == ["id1", "id2"]