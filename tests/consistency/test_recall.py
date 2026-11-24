"""T7 召回层测试（方案 §5.5）。

覆盖：Trie 索引、布隆过滤器、四路召回、融合 min-max 归一化。
"""

from __future__ import annotations
import json
import sqlite3
from pathlib import Path

import pytest

from coordmatch.core.contract import SEG_OFFSETS
from coordmatch.storage.schema import init_db
from coordmatch.storage.store import Store
from coordmatch.engine.trie_index import TrieIndex
from coordmatch.engine.bloom_index import BloomIndex, compute_ngram_bloom, extract_sgr
from coordmatch.engine.matcher import (
    Candidate, trie_recall, inverted_recall_with_window,
    ngram_recall, fuse_candidates, recall,
)


def make_id(s_seg: str, g_seg: str = "00", p_seg: str = "00", r_seg: str = "000") -> str:
    """构造 21 字符 ID：G(2)+P(2)+R(3)+S(6)+L(4)+C(4)。"""
    return g_seg + p_seg + r_seg + s_seg + "0000" + "0000"


@pytest.fixture
def sample_entries():
    """3 个条目，每个 3 个字符 ID。"""
    return [
        ("kb1_doc_000001", "kb1", [make_id("AAAAAA"), make_id("BBBBBB"), make_id("CCCCCC")]),
        ("kb1_doc_000002", "kb1", [make_id("AAAAAA"), make_id("DDDDDD"), make_id("EEEEEE")]),
        ("kb2_doc_000001", "kb2", [make_id("FFFFFF"), make_id("GGGGGG"), make_id("HHHHHH")]),
    ]


@pytest.fixture
def db_with_entries(tmp_path, sample_entries):
    """创建含样本数据的 SQLite DB。"""
    db_path = tmp_path / "test.db"
    conn = init_db(db_path)
    store = Store(conn)
    for entry_id, kb_id, id_seq in sample_entries:
        store.insert_kb_entry(
            entry_id=entry_id, kb_id=kb_id,
            content_text="测试", content_raw="测试",
            content_hash="x" * 64, norm_offset_map=[],
            coord_seq_ref="doc:1", id_sequence=id_seq,
            space_version="v1.0", text_norm_version="tn-v1.0",
        )
        for pos, cid in enumerate(id_seq):
            s_start, s_end = SEG_OFFSETS["S"]
            s_code = cid[s_start:s_end]
            store.insert_seg_inverted("S", s_code, entry_id, pos)
            store.insert_entry_char_set(entry_id, cid)
    store.commit()
    return conn


# ── TrieIndex ──────────────────────────────────────────────────────

class TestTrieIndex:
    def test_build_and_search(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        results = trie.search("AAAAAA")
        assert "kb1_doc_000001" in results
        assert "kb1_doc_000002" in results

    def test_search_no_match(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        assert trie.search("ZZZZZZ") == []

    def test_kb_filter(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        results = trie.search("AAAAAA", kb_filter={"kb2"})
        assert results == []
        results = trie.search("AAAAAA", kb_filter={"kb1"})
        assert len(results) == 2

    def test_search_by_ids(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA"), make_id("FFFFFF")]
        results = trie.search_by_ids(query_ids)
        assert len(results) == 3

    def test_size(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        assert trie.size == 3


# ── BloomIndex ──────────────────────────────────────────────────────

class TestBloomIndex:
    def test_build(self, sample_entries):
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)
        assert bloom.size == 3
        assert bloom.n2_blooms is not None
        assert bloom.n3_blooms is not None
        assert bloom.n2_blooms.shape == (3, 32)

    def test_query_exact_match(self, sample_entries):
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA"), make_id("BBBBBB"), make_id("CCCCCC")]
        results = bloom.query(query_ids, 2, threshold=0.0)
        assert len(results) > 0
        assert results[0][0] == "kb1_doc_000001"

    def test_query_kb_filter(self, sample_entries):
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA"), make_id("BBBBBB")]
        results = bloom.query(query_ids, 2, kb_filter={"kb2"}, threshold=0.0)
        assert all(eid.startswith("kb2") for eid, _ in results)

    def test_compute_ngram_bloom_shape(self):
        ids = [make_id("AAAAAA"), make_id("BBBBBB")]
        bloom = compute_ngram_bloom(ids, 2)
        assert bloom.shape == (32,)
        assert bloom.dtype.name == "uint32"

    def test_compute_ngram_bloom_empty(self):
        bloom = compute_ngram_bloom([], 2)
        assert bloom.shape == (32,)
        assert bloom.sum() == 0

    def test_extract_sgr(self):
        cid = make_id("SSSSSS", g_seg="GG", r_seg="RRR")
        sgr = extract_sgr(cid)
        assert sgr == "GG" + "RRR" + "SSSSSS"


# ── trie_recall ──────────────────────────────────────────────────────

class TestTrieRecall:
    def test_basic_recall(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA")]
        results = trie_recall(query_ids, trie_index=trie)
        assert len(results) == 2
        assert all(c.raw_score == 1.0 for c in results)

    def test_raw_score_partial(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA"), make_id("ZZZZZZ")]
        results = trie_recall(query_ids, trie_index=trie)
        assert len(results) == 2
        assert all(c.raw_score == 0.5 for c in results)

    def test_kb_filter(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA")]
        results = trie_recall(query_ids, allowed_kbs={"kb1"}, trie_index=trie)
        assert len(results) == 2
        results = trie_recall(query_ids, allowed_kbs={"kb2"}, trie_index=trie)
        assert len(results) == 0

    def test_empty_query(self, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        assert trie_recall([], trie_index=trie) == []


# ── inverted_recall_with_window ─────────────────────────────────────

class TestInvertedRecall:
    def test_basic_recall(self, db_with_entries, sample_entries):
        query_ids = [make_id("AAAAAA")]
        results = inverted_recall_with_window(query_ids, db_conn=db_with_entries)
        assert len(results) == 2

    def test_position_window(self, db_with_entries):
        query_ids = [make_id("AAAAAA")]
        results = inverted_recall_with_window(
            query_ids, window=10, db_conn=db_with_entries,
        )
        assert len(results) > 0

    def test_raw_score(self, db_with_entries):
        query_ids = [make_id("AAAAAA"), make_id("BBBBBB"), make_id("CCCCCC")]
        results = inverted_recall_with_window(query_ids, db_conn=db_with_entries)
        top = max(results, key=lambda c: c.raw_score)
        assert top.entry_id == "kb1_doc_000001"

    def test_kb_filter(self, db_with_entries):
        query_ids = [make_id("AAAAAA")]
        results = inverted_recall_with_window(
            query_ids, allowed_kbs={"kb2"}, db_conn=db_with_entries,
        )
        assert len(results) == 0

    def test_empty_query(self, db_with_entries):
        assert inverted_recall_with_window([], db_conn=db_with_entries) == []


# ── ngram_recall ────────────────────────────────────────────────────

class TestNgramRecall:
    def test_basic_recall(self, sample_entries):
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA"), make_id("BBBBBB"), make_id("CCCCCC")]
        results = ngram_recall(query_ids, 2, bloom_index=bloom)
        assert len(results) > 0

    def test_n3(self, sample_entries):
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)
        query_ids = [make_id("AAAAAA"), make_id("BBBBBB"), make_id("CCCCCC")]
        results = ngram_recall(query_ids, 3, bloom_index=bloom)
        assert isinstance(results, list)

    def test_empty_query(self, sample_entries):
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)
        assert ngram_recall([], 2, bloom_index=bloom) == []


# ── fuse_candidates ─────────────────────────────────────────────────

class TestFuseCandidates:
    def test_single_route(self):
        cands = {"trie": [Candidate("e1", 1.0, []), Candidate("e2", 0.5, [])]}
        result = fuse_candidates(cands, {"trie": 1.0})
        assert result[0][0] == "e1"
        assert result[1][0] == "e2"

    def test_min_max_normalization(self):
        cands = {"trie": [Candidate("e1", 10.0, []), Candidate("e2", 5.0, []), Candidate("e3", 0.0, [])]}
        result = fuse_candidates(cands, {"trie": 1.0})
        assert result[0][0] == "e1"
        assert result[0][1] == pytest.approx(1.0)
        assert result[-1][0] == "e3"
        assert result[-1][1] == pytest.approx(0.0)

    def test_unrecalled_contributes_zero(self):
        cands = {
            "trie": [Candidate("e1", 1.0, []), Candidate("e2", 0.5, [])],
            "inv": [Candidate("e1", 1.0, [])],
        }
        result = fuse_candidates(cands, {"trie": 0.5, "inv": 0.5})
        result_dict = dict(result)
        assert result_dict["e1"] > result_dict["e2"]

    def test_std_zero_route_skipped(self):
        cands = {
            "trie": [Candidate("e1", 1.0, []), Candidate("e2", 1.0, [])],
        }
        result = fuse_candidates(cands, {"trie": 1.0})
        assert result[0][1] == pytest.approx(0.0)

    def test_fuse_formula(self):
        cands = {
            "trie": [Candidate("e1", 1.0, []), Candidate("e2", 0.5, [])],
            "inv": [Candidate("e1", 1.0, []), Candidate("e2", 0.0, [])],
        }
        weights = {"trie": 0.2, "inv": 0.3}
        result = fuse_candidates(cands, weights)
        result_dict = dict(result)
        expected_e1 = 1.0 - (1.0 - 0.2 * 1.0) * (1.0 - 0.3 * 1.0)
        expected_e2 = 1.0 - (1.0 - 0.2 * 0.0) * (1.0 - 0.3 * 0.0)
        assert result_dict["e1"] == pytest.approx(expected_e1)
        assert result_dict["e2"] == pytest.approx(expected_e2)

    def test_top_n(self):
        cands = {"trie": [Candidate(f"e{i}", float(i), []) for i in range(10)]}
        result = fuse_candidates(cands, {"trie": 1.0}, top_n=5)
        assert len(result) == 5

    def test_empty(self):
        result = fuse_candidates({})
        assert result == []


# ── recall 主入口 ──────────────────────────────────────────────────

class TestRecallMain:
    def test_full_recall(self, db_with_entries, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)

        query_ids = [make_id("AAAAAA"), make_id("BBBBBB"), make_id("CCCCCC")]
        results, _ = recall(
            query_ids, top_n=200,
            trie_index=trie, bloom_index=bloom, db_conn=db_with_entries,
        )
        assert len(results) > 0
        assert results[0][0] == "kb1_doc_000001"

    def test_kb_filter(self, db_with_entries, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)

        query_ids = [make_id("AAAAAA")]
        results, _ = recall(
            query_ids, allowed_kbs={"kb2"},
            trie_index=trie, bloom_index=bloom, db_conn=db_with_entries,
        )
        for eid, _ in results:
            assert eid.startswith("kb2")

    def test_empty_query(self, db_with_entries, sample_entries):
        trie = TrieIndex()
        trie.build_from_entries(sample_entries)
        bloom = BloomIndex()
        bloom.build_from_entries(sample_entries)

        results, mp = recall(
            [], trie_index=trie, bloom_index=bloom, db_conn=db_with_entries,
        )
        assert results == []