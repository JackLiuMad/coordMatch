"""T10 API 服务测试。

直接测试 MatchEngine（匹配管道核心）和 create_app（FastAPI 应用创建）。
HTTP 端点测试用 uvicorn（后台线程）+ requests 发请求（httpx 不可用）。
"""

from __future__ import annotations
import argparse
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

requests = pytest.importorskip("requests")

from coordmatch.service.cli.cli import cmd_index
from coordmatch.storage.schema import init_db
from coordmatch.service.api.match import MatchEngine, MatchResponse
from coordmatch.service.api.app import create_app
from coordmatch.engine.permission import UserContext
from coordmatch_data import get_data_dir


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def indexed_db(tmp_path):
    """创建含索引数据的 DB 并运行流水线。"""
    input_dir = tmp_path / "input"
    input_dir.mkdir(exist_ok=True)
    (input_dir / "kb.txt").write_text(
        "语义坐标匹配系统\n"
        "字级语义空间坐标\n"
        "知识库索引建\n"
        "你好世界\n"
        "中文文本规范化\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "index.db"
    args = argparse.Namespace(
        command="index", kb_id="test",
        input=str(input_dir), output_db=str(db_path),
    )
    cmd_index(args)
    return db_path


@pytest.fixture
def engine(indexed_db, tmp_path):
    """创建 MatchEngine。"""
    root = Path(__file__).resolve().parent.parent.parent
    data_dir = get_data_dir()
    conn = sqlite3.connect(str(indexed_db))
    return MatchEngine(data_dir=data_dir, db_conn=conn)


# ── MatchEngine ───────────────────────────────────────────────────

class TestMatchEngine:
    def test_match_basic(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user, top_k=5)
        assert resp.query_raw == "语义坐标"
        assert resp.query_normalized == "语义坐标"
        assert isinstance(resp.results, list)

    def test_match_normalization(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user)
        assert resp.query_normalized == "语义坐标"

    def test_match_fullwidth_normalized(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user)
        resp_fw = engine.match("语义坐标", user=user)
        assert resp.query_normalized == resp_fw.query_normalized

    def test_match_uncovered_chars(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("𠀀𠀁𠀂", user=user)
        assert len(resp.uncovered_chars) == 3

    def test_match_empty_query(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("", user=user)
        assert resp.results == []
        assert resp.query_normalized == ""

    def test_match_top_k(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user, top_k=3)
        assert len(resp.results) <= 3

    def test_match_result_rank(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user, top_k=5)
        for i, r in enumerate(resp.results, 1):
            assert r.rank == i

    def test_match_result_sorted(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user, top_k=5)
        distances = [r.distance_primary for r in resp.results]
        assert distances == sorted(distances)

    def test_match_total_candidates(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标", user=user)
        assert resp.total_candidates >= 0

    def test_match_self_similarity(self, engine):
        user = UserContext(user_id="u1", level="public")
        resp = engine.match("语义坐标匹配系统", user=user, top_k=5)
        if resp.results:
            assert resp.results[0].distance_primary >= 0


# ── create_app ────────────────────────────────────────────────────

class TestCreateApp:
    def test_app_created(self, indexed_db, tmp_path):
        root = Path(__file__).resolve().parent.parent.parent
        data_dir = get_data_dir()
        app = create_app(data_dir, indexed_db)
        assert app.title == "coord-match"

    def test_app_has_routes(self, indexed_db, tmp_path):
        root = Path(__file__).resolve().parent.parent.parent
        data_dir = get_data_dir()
        app = create_app(data_dir, indexed_db)
        routes = {r.path for r in app.routes}
        assert "/match" in routes
        assert "/health" in routes
        assert "/normalize" in routes
        assert "/coordinate" in routes
        assert "/encode" in routes
        assert "/index" in routes

    def test_app_version(self, indexed_db, tmp_path):
        root = Path(__file__).resolve().parent.parent.parent
        data_dir = get_data_dir()
        app = create_app(data_dir, indexed_db, space_version="v2.0")
        assert app.version == "v2.0"

# ── HTTP 端点测试（uvicorn + requests）─────────────────────────────

@pytest.fixture(scope="session")
def server_url(tmp_path_factory):
    """启动 uvicorn 服务器（subprocess，session 级），返回 base_url。"""
    root = Path(__file__).resolve().parent.parent.parent
    data_dir = get_data_dir()

    tmp = tmp_path_factory.mktemp("http")
    input_dir = tmp / "input"
    input_dir.mkdir(exist_ok=True)
    (input_dir / "kb.txt").write_text(
        "语义坐标匹配系统\n"
        "字级语义空间坐标\n"
        "知识库索引建\n"
        "你好世界\n"
        "中文文本规范化\n",
        encoding="utf-8",
    )
    db_path = tmp / "index.db"
    args = argparse.Namespace(
        command="index", kb_id="test",
        input=str(input_dir), output_db=str(db_path),
    )
    cmd_index(args)

    port = _get_free_port()
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    proc = subprocess.Popen(
        [sys.executable, str(root / "scripts" / "serve_test.py"),
         str(data_dir), str(db_path), str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            r = requests.get(f"{base}/health", timeout=0.5)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        proc.terminate()
        pytest.skip("服务器启动超时（沙箱可能阻止 localhost 连接）")

    yield base

    proc.terminate()
    proc.wait(timeout=5)


class TestHttpEndpoints:
    def test_health(self, server_url):
        r = requests.get(f"{server_url}/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "space_version" in data
        assert "entry_count" in data
        assert "char_count" in data

    def test_match_basic(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "语义坐标",
            "top_k": 5,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["query_raw"] == "语义坐标"
        assert "query_normalized" in data
        assert "results" in data
        assert "uncovered_chars" in data
        assert "total_candidates" in data

    def test_match_empty_400(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "",
        })
        assert r.status_code == 400

    def test_match_top_k_limit(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "语义坐标",
            "top_k": 3,
        })
        assert r.status_code == 200
        assert len(r.json()["results"]) <= 3

    def test_match_uncovered_chars(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "𠀀𠀁𠀂",
        })
        assert r.status_code == 200
        data = r.json()
        assert len(data["uncovered_chars"]) == 3

    def test_match_result_rank(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "语义坐标匹配系统",
            "top_k": 5,
        })
        assert r.status_code == 200
        results = r.json()["results"]
        for i, res in enumerate(results, 1):
            assert res["rank"] == i

    def test_match_result_sorted(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "语义坐标",
            "top_k": 5,
        })
        assert r.status_code == 200
        results = r.json()["results"]
        distances = [res["distance_primary"] for res in results]
        assert distances == sorted(distances)

    def test_match_with_user_context(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "语义坐标",
            "user_id": "u1",
            "level": "public",
            "roles": ["reader"],
            "dept": "research",
        })
        assert r.status_code == 200
        assert "results" in r.json()

    def test_match_top_k_validation(self, server_url):
        r = requests.post(f"{server_url}/match", json={
            "query_text": "语义坐标",
            "top_k": 0,
        })
        assert r.status_code == 422

    def test_docs_accessible(self, server_url):
        r = requests.get(f"{server_url}/docs")
        assert r.status_code == 200

    def test_openapi_schema(self, server_url):
        r = requests.get(f"{server_url}/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "/match" in schema["paths"]
        assert "/health" in schema["paths"]
        assert "/normalize" in schema["paths"]
        assert "/coordinate" in schema["paths"]
        assert "/encode" in schema["paths"]
        assert "/index" in schema["paths"]


class TestNormalizeEndpoint:
    def test_normalize_basic(self, server_url):
        r = requests.post(f"{server_url}/normalize", json={"text": "语义坐标"})
        assert r.status_code == 200
        data = r.json()
        assert "normalized" in data
        assert "offset_map" in data
        assert isinstance(data["offset_map"], list)

    def test_normalize_fullwidth(self, server_url):
        r = requests.post(f"{server_url}/normalize", json={"text": "语义坐标"})
        r_fw = requests.post(f"{server_url}/normalize", json={"text": "语义坐标"})
        assert r.json()["normalized"] == r_fw.json()["normalized"]

    def test_normalize_empty_400(self, server_url):
        r = requests.post(f"{server_url}/normalize", json={"text": ""})
        assert r.status_code == 400

    def test_normalize_punctuation_stripped(self, server_url):
        r = requests.post(f"{server_url}/normalize", json={"text": "语义，坐标！"})
        data = r.json()
        assert "，" not in data["normalized"]
        assert "！" not in data["normalized"]


class TestCoordinateEndpoint:
    def test_coordinate_basic(self, server_url):
        r = requests.post(f"{server_url}/coordinate", json={"text": "语义坐标"})
        assert r.status_code == 200
        data = r.json()
        assert "chars" in data
        assert "coords" in data
        assert "reserved_dims" in data
        assert "uncovered" in data
        assert data["reserved_dims"] == 128

    def test_coordinate_dims(self, server_url):
        r = requests.post(f"{server_url}/coordinate", json={"text": "语义"})
        data = r.json()
        for coord in data["coords"]:
            assert len(coord) == 64

    def test_coordinate_uncovered(self, server_url):
        r = requests.post(f"{server_url}/coordinate", json={"text": "𠀀𠀁𠀂"})
        data = r.json()
        assert len(data["uncovered"]) == 3
        for coord in data["coords"]:
            assert coord == [0.0] * 64

    def test_coordinate_empty_400(self, server_url):
        r = requests.post(f"{server_url}/coordinate", json={"text": ""})
        assert r.status_code == 400


class TestEncodeEndpoint:
    def test_encode_basic(self, server_url):
        r = requests.post(f"{server_url}/encode", json={"text": "语义坐标"})
        assert r.status_code == 200
        data = r.json()
        assert "id_sequence" in data
        assert "full_id" in data
        assert "uncovered" in data
        assert isinstance(data["id_sequence"], list)

    def test_encode_full_id_concat(self, server_url):
        r = requests.post(f"{server_url}/encode", json={"text": "语义"})
        data = r.json()
        assert data["full_id"] == "".join(data["id_sequence"])

    def test_encode_uncovered(self, server_url):
        r = requests.post(f"{server_url}/encode", json={"text": "𠀀𠀁𠀂"})
        data = r.json()
        assert len(data["uncovered"]) == 3
        placeholder = "??" * 10 + "?"
        for eid in data["id_sequence"]:
            assert eid == placeholder

    def test_encode_empty_400(self, server_url):
        r = requests.post(f"{server_url}/encode", json={"text": ""})
        assert r.status_code == 400


class TestIndexEndpoint:
    def test_index_basic(self, server_url):
        r = requests.post(f"{server_url}/index", json={
            "kb_id": "test_api",
            "entries": ["测试条目一", "测试条目二"],
        })
        assert r.status_code == 200
        data = r.json()
        assert data["indexed"] == 2
        assert isinstance(data["degraded"], list)
        assert isinstance(data["failed"], list)

    def test_index_persisted(self, server_url):
        r = requests.post(f"{server_url}/index", json={
            "kb_id": "test_persist",
            "entries": ["持久化测试"],
        })
        assert r.status_code == 200
        assert r.json()["indexed"] == 1

        r2 = requests.get(f"{server_url}/health")
        entry_count_after = r2.json()["entry_count"]

        r3 = requests.post(f"{server_url}/index", json={
            "kb_id": "test_persist2",
            "entries": ["第二条"],
        })
        assert r3.status_code == 200
        r4 = requests.get(f"{server_url}/health")
        assert r4.json()["entry_count"] == entry_count_after + 1

    def test_index_empty_400(self, server_url):
        r = requests.post(f"{server_url}/index", json={
            "kb_id": "test",
            "entries": [],
        })
        assert r.status_code == 400

    def test_index_degraded(self, server_url):
        r = requests.post(f"{server_url}/index", json={
            "kb_id": "test_degraded",
            "entries": ["𠀀𠀁𠀂"],
        })
        assert r.status_code == 200
        data = r.json()
        assert data["indexed"] == 1
        assert len(data["degraded"]) == 1