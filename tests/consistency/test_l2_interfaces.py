"""M5 L2 接口契约测试。

验证 5 个 L2 接口的参考实现满足接口契约：
  - EntryStoreInterface / SqliteEntryStoreReference
  - InvertedIndexInterface / SqliteInvertedIndexReference
  - BloomIndexInterface / SqliteBloomIndexReference
  - SeqStoreInterface（M6 实现）
  - CoordinateStoreInterface（M6 实现）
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
from coordmatch.storage.store import (
    Store,
    SqliteEntryStoreReference,
    SqliteInvertedIndexReference,
    SqliteBloomIndexReference,
)
from coordmatch.storage.schema import init_db


@pytest.fixture
def db_conn(tmp_path):
    db_path = tmp_path / "test.db"
    conn = init_db(db_path)
    yield conn
    conn.close()


class TestEntryStoreInterface:
    """EntryStoreInterface 契约测试。"""

    def test_reference_inherits_interface(self):
        assert issubclass(SqliteEntryStoreReference, EntryStoreInterface)

    def test_cannot_instantiate_interface(self):
        with pytest.raises(TypeError):
            EntryStoreInterface()

    def test_insert_and_get(self, db_conn):
        store = SqliteEntryStoreReference(db_conn)
        store.insert_kb_entry(
            entry_id="e1", kb_id="kb1",
            content_text="测试", content_raw="测试",
            content_hash="x" * 64, norm_offset_map=[],
            coord_seq_ref="doc:1", id_sequence=["0" * 21],
            space_version="v1.0", text_norm_version="tn-v1.0",
        )
        db_conn.commit()
        result = store.get_kb_entry("e1")
        assert result is not None
        assert result["entry_id"] == "e1"
        assert result["id_sequence"] == ["0" * 21]

    def test_get_nonexistent(self, db_conn):
        store = SqliteEntryStoreReference(db_conn)
        assert store.get_kb_entry("nonexistent") is None


class TestInvertedIndexInterface:
    """InvertedIndexInterface 契约测试。"""

    def test_reference_inherits_interface(self):
        assert issubclass(SqliteInvertedIndexReference, InvertedIndexInterface)

    def test_cannot_instantiate_interface(self):
        with pytest.raises(TypeError):
            InvertedIndexInterface()

    def test_insert(self, db_conn):
        idx = SqliteInvertedIndexReference(db_conn)
        idx.insert_seg_inverted("S", "AAAAAA", "e1", 0)
        db_conn.commit()
        cursor = db_conn.execute(
            "SELECT * FROM seg_inverted WHERE entry_id = ?", ("e1",),
        )
        assert cursor.fetchone() is not None


class TestBloomIndexInterface:
    """BloomIndexInterface 契约测试。"""

    def test_reference_inherits_interface(self):
        assert issubclass(SqliteBloomIndexReference, BloomIndexInterface)

    def test_cannot_instantiate_interface(self):
        with pytest.raises(TypeError):
            BloomIndexInterface()

    def test_insert_ngram_signature(self, db_conn):
        bloom = SqliteBloomIndexReference(db_conn)
        bloom.insert_ngram_signature("e1", 2, b"\x01\x02\x03")
        db_conn.commit()
        cursor = db_conn.execute(
            "SELECT * FROM ngram_signature WHERE entry_id = ?", ("e1",),
        )
        assert cursor.fetchone() is not None

    def test_insert_entry_char_set(self, db_conn):
        bloom = SqliteBloomIndexReference(db_conn)
        bloom.insert_entry_char_set("e1", "测")
        db_conn.commit()
        cursor = db_conn.execute(
            "SELECT * FROM entry_char_set WHERE entry_id = ? AND char = ?",
            ("e1", "测"),
        )
        assert cursor.fetchone() is not None


class TestStoreFacade:
    """Store 门面委托测试。"""

    def test_store_has_entry_store(self, db_conn):
        store = Store(db_conn)
        assert isinstance(store.entry_store, SqliteEntryStoreReference)

    def test_store_has_inverted_index(self, db_conn):
        store = Store(db_conn)
        assert isinstance(store.inverted_index, SqliteInvertedIndexReference)

    def test_store_has_bloom_index(self, db_conn):
        store = Store(db_conn)
        assert isinstance(store.bloom_index, SqliteBloomIndexReference)

    def test_store_delegates_insert_kb_entry(self, db_conn):
        store = Store(db_conn)
        store.insert_kb_entry(
            entry_id="e1", kb_id="kb1",
            content_text="测试", content_raw="测试",
            content_hash="x" * 64, norm_offset_map=[],
            coord_seq_ref="doc:1", id_sequence=["0" * 21],
            space_version="v1.0", text_norm_version="tn-v1.0",
        )
        db_conn.commit()
        assert store.get_kb_entry("e1") is not None

    def test_store_delegates_insert_seg_inverted(self, db_conn):
        store = Store(db_conn)
        store.insert_seg_inverted("S", "AAAAAA", "e1", 0)
        db_conn.commit()
        cursor = db_conn.execute(
            "SELECT * FROM seg_inverted WHERE entry_id = ?", ("e1",),
        )
        assert cursor.fetchone() is not None

    def test_store_delegates_bloom_index(self, db_conn):
        store = Store(db_conn)
        store.insert_ngram_signature("e1", 2, b"\x01")
        store.insert_entry_char_set("e1", "测")
        db_conn.commit()
        assert db_conn.execute(
            "SELECT 1 FROM ngram_signature WHERE entry_id = ?", ("e1",),
        ).fetchone() is not None
        assert db_conn.execute(
            "SELECT 1 FROM entry_char_set WHERE entry_id = ? AND char = ?",
            ("e1", "测"),
        ).fetchone() is not None


class TestUnimplementedInterfaces:
    """SeqStoreInterface 和 CoordinateStoreInterface 契约测试（M6 实现）。"""

    def test_seq_store_cannot_instantiate(self):
        with pytest.raises(TypeError):
            SeqStoreInterface()

    def test_coordinate_store_cannot_instantiate(self):
        with pytest.raises(TypeError):
            CoordinateStoreInterface()