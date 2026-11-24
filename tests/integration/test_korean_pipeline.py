"""Phase 5 韩语集成测试：索引→召回→精排→匹配全流程。

覆盖：
  - SDK 模式：KoreanCoordMatchClient → index → match → 断言
  - 基本索引匹配
  - 短关键词查询
  - 多知识库索引
  - 空查询不崩溃
  - 无匹配返回空结果
  - 结果确定性
"""

from __future__ import annotations

import pytest

from coordmatch.sdk.ko_python import KoreanCoordMatchClient


@pytest.fixture
def ko_client(tmp_path):
    db_path = tmp_path / "test_ko.db"
    with KoreanCoordMatchClient(db_path) as client:
        yield client


class TestKoreanSDKPipeline:
    """韩语 SDK 模式端到端链路。"""

    def test_basic_index_match(self, ko_client):
        """索引后能查到结果。"""
        n = ko_client.index("kb1", [
            "품질보증기간",
            "계약위반책임",
        ])
        assert n == 2

        result = ko_client.match("품질", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_short_keyword(self, ko_client):
        """短关键词查询。"""
        ko_client.index("kb1", [
            "품질기준",
            "수량요구",
            "서비스품질",
        ])

        result = ko_client.match("품질", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_multiple_kbs(self, ko_client):
        """多知识库索引后分别匹配。"""
        ko_client.index("kb1", ["품질보증"])
        ko_client.index("kb2", ["계약위반"])

        r1 = ko_client.match("품질", top_k=3, scenario="text")
        assert len(r1.results) > 0

        r2 = ko_client.match("계약", top_k=3, scenario="text")
        assert len(r2.results) > 0

    def test_empty_query(self, ko_client):
        """空查询不崩溃。"""
        ko_client.index("kb1", ["테스트"])
        result = ko_client.match("", top_k=3, scenario="text")
        assert result is not None

    def test_no_match(self, ko_client):
        """无匹配时返回空结果。"""
        ko_client.index("kb1", ["품질"])
        result = ko_client.match("xyzabc12345", top_k=3, scenario="text")
        assert len(result.results) == 0

    def test_deterministic_results(self, ko_client):
        """相同查询两次结果一致。"""
        ko_client.index("kb1", ["품질보증", "계약위반"])
        r1 = ko_client.match("품질", top_k=3, scenario="text")
        r2 = ko_client.match("품질", top_k=3, scenario="text")
        assert len(r1.results) == len(r2.results)
        for a, b in zip(r1.results, r2.results):
            assert a.entry_id == b.entry_id
            assert a.distance_primary == b.distance_primary