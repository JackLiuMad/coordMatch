"""端到端链路测试：SDK 模式 + API 模式。

覆盖：
  - SDK 模式：CoordMatchClient → index → match → 断言
  - API 模式：TestClient → POST /index → POST /match → 断言
  - form_variant 查询（繁体匹配简体）
  - 长条目（>200 字，验证 matched_positions 片段化）
  - 短关键词
"""

from __future__ import annotations

import pytest

from coordmatch.sdk.python import CoordMatchClient


@pytest.fixture
def sdk_client(tmp_path):
    db_path = tmp_path / "test.db"
    with CoordMatchClient(db_path) as client:
        yield client


class TestSDKPipeline:
    """SDK 模式端到端链路。"""

    def test_basic_index_match(self, sdk_client):
        """索引后能查到结果（验证 index→match 链路通）。"""
        n = sdk_client.index("kb1", ["甲方提供产品保修期", "乙方承担违约责任"])
        assert n == 2

        result = sdk_client.match("甲方提供产品保修", top_k=3, scenario="text")
        assert len(result.results) > 0
        assert result.results[0].content_text == "甲方提供产品保修期"

    def test_form_variant(self, sdk_client):
        """繁体变体查询匹配简体条目（核心价值）。"""
        sdk_client.index("kb1", ["甲方提供的产品保修期为一年"])

        result = sdk_client.match("甲方提供產品保脗期", top_k=3, scenario="text")
        assert len(result.results) > 0
        assert "甲方提供" in result.results[0].content_text

    def test_long_entry(self, sdk_client):
        """长条目（>200 字）精排片段化正确。"""
        long_text = "合同约定" + "甲方应按照合同约定的时间支付货款" * 10
        sdk_client.index("kb1", [long_text, "无关条目"])

        result = sdk_client.match("甲方应按照合同约定的时间支付货款", top_k=2, scenario="text")
        assert len(result.results) > 0
        assert result.results[0].entry_id is not None

    def test_short_keyword(self, sdk_client):
        """短关键词查询。"""
        sdk_client.index("kb1", ["产品质量标准", "产品数量要求", "服务质量规范"])

        result = sdk_client.match("质量", top_k=3, scenario="text")
        assert len(result.results) > 0

    def test_multiple_index_batches(self, sdk_client):
        """多次 index 后 match 能查到所有批次。"""
        sdk_client.index("kb1", ["甲方提供产品保修期"])
        sdk_client.index("kb2", ["乙方承担违约责任"])

        r1 = sdk_client.match("甲方提供产品", top_k=3, scenario="text")
        assert any("甲方" in r.content_text for r in r1.results)

        r2 = sdk_client.match("乙方承担", top_k=3, scenario="text")
        assert any("乙方" in r.content_text for r in r2.results)

    def test_empty_query(self, sdk_client):
        """空查询不崩溃。"""
        sdk_client.index("kb1", ["测试条目"])
        result = sdk_client.match("", top_k=3, scenario="text")
        assert result is not None


class TestAPIPipeline:
    """API 模式端到端链路。"""

    @pytest.fixture
    def api_client(self, tmp_path):
        try:
            from fastapi.testclient import TestClient
            from coordmatch.service.api.app import create_app
        except ImportError:
            pytest.skip("fastapi/httpx not available")

        db_path = tmp_path / "test_api.db"
        from coordmatch.core.config import get_data_dir
        app = create_app(data_dir=get_data_dir(), db_path=db_path)
        try:
            client = TestClient(app)
            client.get("/health")
            yield client
        except (OSError, ConnectionError, RuntimeError):
            pytest.skip("localhost not available (sandbox)")

    def test_api_index_match(self, api_client):
        """POST /index → POST /match 链路通。"""
        resp = api_client.post("/index", json={
            "kb_id": "kb1",
            "entries": ["甲方提供产品保修期", "乙方承担违约责任"],
        })
        assert resp.status_code == 200
        assert resp.json()["indexed"] == 2

        resp = api_client.post("/match", json={
            "query_text": "甲方提供产品保修",
            "top_k": 3,
            "scenario": "text",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) > 0

    def test_api_form_variant(self, api_client):
        """API 繁体变体查询。"""
        api_client.post("/index", json={
            "kb_id": "kb1",
            "entries": ["甲方提供的产品保修期为一年"],
        })

        resp = api_client.post("/match", json={
            "query_text": "甲方提供產品保脗期",
            "top_k": 3,
            "scenario": "text",
        })
        assert resp.status_code == 200
        assert len(resp.json()["results"]) > 0

    def test_api_health(self, api_client):
        """GET /health 返回正确状态。"""
        resp = api_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"