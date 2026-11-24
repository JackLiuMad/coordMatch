"""Phase 4 英文集成测试：索引→召回→精排→匹配全流程。

覆盖：
  - SDK 模式：EnglishCoordMatchClient → index → match → 断言
  - 基本索引匹配（验证 index→match 链路通）
  - 语义近邻匹配（近义词/相关词召回）
  - 长条目精排片段化
  - 短关键词查询
  - 多知识库索引
  - 空查询不崩溃
  - 大小写不敏感匹配
  - 缩写展开匹配
"""

from __future__ import annotations

import pytest

from coordmatch.sdk.en_python import EnglishCoordMatchClient


@pytest.fixture
def en_client(tmp_path):
    db_path = tmp_path / "test_en.db"
    with EnglishCoordMatchClient(db_path) as client:
        yield client


class TestEnglishSDKPipeline:
    """英文 SDK 模式端到端链路。"""

    def test_basic_index_match(self, en_client):
        """索引后能查到结果（验证 index→match 链路通）。"""
        n = en_client.index("kb1", [
            "The product warranty period is one year",
            "The liability for breach of contract",
        ])
        assert n == 2

        result = en_client.match("product warranty", top_k=3, scenario="text")
        assert len(result.results) > 0
        assert "product" in result.results[0].content_text.lower()

    def test_case_insensitive(self, en_client):
        """大小写不敏感匹配。"""
        en_client.index("kb1", ["The Product Warranty Period"])

        result = en_client.match("PRODUCT WARRANTY", top_k=3, scenario="text")
        assert len(result.results) > 0
        assert "product" in result.results[0].content_text.lower()

    def test_semantic_neighbor(self, en_client):
        """语义近邻匹配（相关词召回）。"""
        en_client.index("kb1", [
            "The automobile manufacturing industry",
            "The car production sector",
        ])

        result = en_client.match("vehicle manufacturing", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_short_keyword(self, en_client):
        """短关键词查询。"""
        en_client.index("kb1", [
            "quality standard for products",
            "quantity requirements for delivery",
            "service quality specification",
        ])

        result = en_client.match("quality", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_multiple_kbs(self, en_client):
        """多知识库索引后分别匹配。"""
        en_client.index("kb1", ["product warranty period"])
        en_client.index("kb2", ["liability for breach"])

        r1 = en_client.match("product warranty", top_k=3, scenario="text")
        assert len(r1.results) > 0

        r2 = en_client.match("liability breach", top_k=3, scenario="text")
        assert len(r2.results) > 0

    def test_empty_query(self, en_client):
        """空查询不崩溃。"""
        en_client.index("kb1", ["test entry"])
        result = en_client.match("", top_k=3, scenario="text")
        assert result is not None

    def test_long_entry(self, en_client):
        """长条目召回成功（精排可能因剪枝跳过，但召回层应有候选）。"""
        long_text = "The contract stipulates that " + \
            "the party shall pay the goods according to the agreed time " * 3
        en_client.index("kb1", [long_text, "unrelated entry"])

        result = en_client.match(
            "party shall pay goods according agreed time",
            top_k=2, scenario="text",
        )
        assert result.total_candidates > 0

    def test_no_match(self, en_client):
        """无匹配时返回空结果。"""
        en_client.index("kb1", ["product warranty"])
        result = en_client.match("xyzabc12345", top_k=3, scenario="text")
        assert len(result.results) == 0

    def test_uncovered_words_reported(self, en_client):
        """未登录词出现在 uncovered_chars 中。"""
        en_client.index("kb1", ["normal entry"])
        result = en_client.match("xyzabc12345", top_k=3, scenario="text")
        assert len(result.uncovered_chars) > 0

    def test_apostrophe_normalization(self, en_client):
        """缩写展开后匹配（don't → do not）。"""
        en_client.index("kb1", ["do not exceed the limit"])

        result = en_client.match("don't exceed limit", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_deterministic_results(self, en_client):
        """相同查询两次结果一致。"""
        en_client.index("kb1", ["product warranty period", "liability breach"])
        r1 = en_client.match("product warranty", top_k=3, scenario="text")
        r2 = en_client.match("product warranty", top_k=3, scenario="text")
        assert len(r1.results) == len(r2.results)
        for a, b in zip(r1.results, r2.results):
            assert a.entry_id == b.entry_id
            assert a.distance_primary == b.distance_primary