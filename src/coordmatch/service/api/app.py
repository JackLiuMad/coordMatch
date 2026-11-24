"""L1.api.app: FastAPI 应用（T10）。

端点（方案 §5.7）：
  POST /normalize  — 文本规范化
  POST /coordinate — 字符坐标查询
  POST /encode     — ID 编码
  POST /index      — 批量索引
  POST /match      — 语义坐标匹配
  GET  /health     — 健康检查
"""

from __future__ import annotations
import sqlite3
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ...storage.schema import init_db
from ...storage.store import Store
from ...engine.indexer import Indexer
from .match import MatchEngine, MatchResponse
from ...engine.permission import UserContext


class MatchRequest(BaseModel):
    query_text: str = Field(..., description="查询文本")
    top_k: int = Field(10, ge=1, le=100, description="返回前 K 个结果")
    top_n: int = Field(200, ge=1, le=1000, description="召回候选数上限")
    user_id: str = Field("anonymous", description="用户 ID")
    level: str = Field("public", description="用户密级")
    roles: list[str] = Field(default_factory=list, description="用户角色")
    dept: str = Field("", description="用户部门")
    scenario: str = Field("text", description="场景路由: 'text' 走路径1, 'code' 走 BM25, 'cross_entry' 走 BM25")


class MatchResultModel(BaseModel):
    entry_id: str
    content_text: str
    distance_primary: float
    distance_euclidean: float
    distance_cosine: float
    rank: int
    entry_match_start: int = 0
    entry_match_end: int = 0


class MatchResponseModel(BaseModel):
    query_raw: str
    query_normalized: str
    uncovered_chars: list[str]
    results: list[MatchResultModel]
    total_candidates: int


class HealthResponse(BaseModel):
    status: str
    space_version: str
    entry_count: int
    char_count: int


class NormalizeRequest(BaseModel):
    text: str = Field(..., description="待规范化文本")
    text_norm_version: str = Field("tn-v1.0", description="规范化版本")


class NormalizeResponseModel(BaseModel):
    normalized: str
    offset_map: list[dict]


class CoordinateRequest(BaseModel):
    text: str = Field(..., description="待编码文本")
    space_version: str = Field("v1.0", description="坐标空间版本")


class CoordinateResponseModel(BaseModel):
    chars: list[str]
    coords: list[list[float]]
    reserved_dims: int
    uncovered: list[str]


class EncodeRequest(BaseModel):
    text: str = Field(..., description="待编码文本")
    space_version: str = Field("v1.0", description="坐标空间版本")


class EncodeResponseModel(BaseModel):
    id_sequence: list[str]
    full_id: str
    uncovered: list[str]


class IndexRequest(BaseModel):
    kb_id: str = Field(..., description="知识库 ID")
    entries: list[str] = Field(..., description="条目文本列表")


class IndexResponseModel(BaseModel):
    indexed: int
    degraded: list[str]
    failed: list[str]


def create_app(
    data_dir: Path,
    db_path: Path,
    space_version: str = "v1.0",
    text_norm_version: str = "tn-v1.0",
) -> FastAPI:
    """创建 FastAPI 应用实例。"""
    app = FastAPI(
        title="coord-match",
        description="字级语义坐标匹配系统",
        version=space_version,
    )

    conn = init_db(db_path, check_same_thread=False)
    engine = MatchEngine(
        data_dir=data_dir,
        db_conn=conn,
        space_version=space_version,
        text_norm_version=text_norm_version,
    )
    store = Store(conn)
    indexer = Indexer(
        store=store,
        char_id_map=engine.char_id_map,
        space_version=space_version,
        text_norm_version=text_norm_version,
    )

    @app.post("/normalize", response_model=NormalizeResponseModel)
    def normalize(req: NormalizeRequest) -> NormalizeResponseModel:
        if not req.text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        norm_result = engine.normalizer.normalize(req.text)
        return NormalizeResponseModel(
            normalized=norm_result.text,
            offset_map=norm_result.offset_map.to_list(),
        )

    @app.post("/coordinate", response_model=CoordinateResponseModel)
    def coordinate(req: CoordinateRequest) -> CoordinateResponseModel:
        if not req.text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        norm_result = engine.normalizer.normalize(req.text)
        chars = list(norm_result.text)
        coords: list[list[float]] = []
        uncovered: list[str] = []
        for ch in chars:
            if ch in engine.char_coord_map:
                coords.append(
                    engine.char_coord_map[ch][:engine.active_dims].tolist()
                )
            else:
                coords.append([0.0] * engine.active_dims)
                uncovered.append(ch)
        return CoordinateResponseModel(
            chars=chars,
            coords=coords,
            reserved_dims=192 - engine.active_dims,
            uncovered=uncovered,
        )

    @app.post("/encode", response_model=EncodeResponseModel)
    def encode(req: EncodeRequest) -> EncodeResponseModel:
        if not req.text:
            raise HTTPException(status_code=400, detail="text 不能为空")
        norm_result = engine.normalizer.normalize(req.text)
        placeholder = "??" * 10 + "?"
        id_sequence: list[str] = []
        uncovered: list[str] = []
        for ch in norm_result.text:
            if ch in engine.char_id_map:
                id_sequence.append(engine.char_id_map[ch])
            else:
                id_sequence.append(placeholder)
                uncovered.append(ch)
        return EncodeResponseModel(
            id_sequence=id_sequence,
            full_id="".join(id_sequence),
            uncovered=uncovered,
        )

    @app.post("/index", response_model=IndexResponseModel)
    def index(req: IndexRequest) -> IndexResponseModel:
        if not req.entries:
            raise HTTPException(status_code=400, detail="entries 不能为空")
        indexed_count = 0
        degraded: list[str] = []
        failed: list[str] = []
        for text in req.entries:
            entry_id = f"{req.kb_id}_{uuid.uuid4().hex[:12]}"
            try:
                norm_result = engine.normalizer.normalize(text)
                result = indexer.index_entry(
                    entry_id=entry_id,
                    kb_id=req.kb_id,
                    norm_text=norm_result.text,
                    raw_text=text,
                    norm_offset_map=norm_result.offset_map.to_list(),
                    coord_seq_ref=f"api:{entry_id}",
                )
                indexed_count += 1
                if result.quality_flag == "degraded":
                    degraded.append(entry_id)
            except Exception as exc:
                failed.append(f"{entry_id}: {exc}")
        store.commit()
        engine.rebuild_indices()
        return IndexResponseModel(
            indexed=indexed_count,
            degraded=degraded,
            failed=failed,
        )

    @app.post("/match", response_model=MatchResponseModel)
    def match(req: MatchRequest) -> MatchResponseModel:
        if not req.query_text:
            raise HTTPException(status_code=400, detail="query_text 不能为空")

        user = UserContext(
            user_id=req.user_id,
            level=req.level,
            roles=frozenset(req.roles),
            dept=req.dept,
        )

        resp = engine.match(
            query_text=req.query_text,
            user=user,
            top_k=req.top_k,
            top_n=req.top_n,
            scenario=req.scenario,
        )

        return MatchResponseModel(
            query_raw=resp.query_raw,
            query_normalized=resp.query_normalized,
            uncovered_chars=resp.uncovered_chars,
            results=[
                MatchResultModel(
                    entry_id=r.entry_id,
                    content_text=r.content_text,
                    distance_primary=r.distance_primary,
                    distance_euclidean=r.distance_euclidean,
                    distance_cosine=r.distance_cosine,
                    rank=r.rank,
                    entry_match_start=r.entry_match_start,
                    entry_match_end=r.entry_match_end,
                )
                for r in resp.results
            ],
            total_candidates=resp.total_candidates,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        entry_count = conn.execute(
            "SELECT COUNT(*) FROM kb_entry"
        ).fetchone()[0]
        return HealthResponse(
            status="ok",
            space_version=space_version,
            entry_count=entry_count,
            char_count=len(engine.char_id_map),
        )

    return app