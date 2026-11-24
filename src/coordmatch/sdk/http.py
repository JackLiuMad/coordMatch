"""SDK HTTP 模式：通过 HTTP API 调用。

用法:
    from coordmatch.sdk.http import CoordMatchHttpClient

    client = CoordMatchHttpClient("http://localhost:8000")
    results = client.match("曱方提供产品保修期")
"""

from __future__ import annotations
import urllib.request
import urllib.error
import json


class CoordMatchHttpClient:
    """coordmatch HTTP SDK。"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self._base_url = base_url.rstrip("/")

    def _post(self, path: str, data: dict) -> dict:
        url = f"{self._base_url}{path}"
        body = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"API error {e.code}: {e.read().decode()}") from e

    def match(
        self, query: str, top_k: int = 10, scenario: str = "text",
    ) -> dict:
        """查询匹配。"""
        return self._post("/match", {
            "query_text": query,
            "top_k": top_k,
            "scenario": scenario,
        })

    def normalize(self, text: str) -> dict:
        """文本规范化。"""
        return self._post("/normalize", {"text": text})

    def health(self) -> dict:
        """健康检查。"""
        url = f"{self._base_url}/health"
        with urllib.request.urlopen(url) as resp:
            return json.loads(resp.read())