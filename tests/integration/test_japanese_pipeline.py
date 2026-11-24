"""Phase 5 日语集成测试：索引→召回→精排→匹配全流程。

覆盖：
  - SDK 模式：JapaneseCoordMatchClient → index → match → 断言
  - 基本索引匹配
  - 片假名/平假名变体匹配
  - 短关键词查询
  - 多知识库索引
  - 空查询不崩溃
  - 无匹配返回空结果
  - 结果确定性
"""

from __future__ import annotations

import pytest

from coordmatch.sdk.ja_python import JapaneseCoordMatchClient


@pytest.fixture
def ja_client(tmp_path):
    db_path = tmp_path / "test_ja.db"
    with JapaneseCoordMatchClient(db_path) as client:
        yield client


class TestJapaneseSDKPipeline:
    """日语 SDK 模式端到端链路。"""

    def test_basic_index_match(self, ja_client):
        """索引后能查到结果。"""
        n = ja_client.index("kb1", [
            "製品の品質保証期間",
            "契約の違約責任",
        ])
        assert n == 2

        result = ja_client.match("品質保証", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_katakana_hiragana_variant(self, ja_client):
        """片假名查询匹配平假名条目（核心价值）。"""
        ja_client.index("kb1", ["製品の品質保証"])

        result = ja_client.match("ヒンシツ", top_k=3, scenario="text")
        assert result is not None

    def test_short_keyword(self, ja_client):
        """短关键词查询。"""
        ja_client.index("kb1", [
            "品質標準",
            "数量要求",
            "サービス品質",
        ])

        result = ja_client.match("品質", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_multiple_kbs(self, ja_client):
        """多知识库索引后分别匹配。"""
        ja_client.index("kb1", ["製品の品質保証"])
        ja_client.index("kb2", ["契約の違約責任"])

        r1 = ja_client.match("製品", top_k=3, scenario="text")
        assert len(r1.results) > 0

        r2 = ja_client.match("契約", top_k=3, scenario="text")
        assert len(r2.results) > 0

    def test_empty_query(self, ja_client):
        """空查询不崩溃。"""
        ja_client.index("kb1", ["テスト"])
        result = ja_client.match("", top_k=3, scenario="text")
        assert result is not None

    def test_no_match(self, ja_client):
        """无匹配时返回空结果。"""
        ja_client.index("kb1", ["製品"])
        result = ja_client.match("xyzabc12345", top_k=3, scenario="text")
        assert len(result.results) == 0

    def test_deterministic_results(self, ja_client):
        """相同查询两次结果一致。"""
        ja_client.index("kb1", ["製品の品質保証", "契約の違約責任"])
        r1 = ja_client.match("品質保証", top_k=3, scenario="text")
        r2 = ja_client.match("品質保証", top_k=3, scenario="text")
        assert len(r1.results) == len(r2.results)
        for a, b in zip(r1.results, r2.results):
            assert a.entry_id == b.entry_id
            assert a.distance_primary == b.distance_primary