"""L1.api.match: 匹配引擎（T10 核心管道）。

整合 normalize → encode → recall → permission filter → rerank → response。
启动时加载 char_id_map / char_coordinate 并构建 Trie / Bloom 索引。
"""

from __future__ import annotations
import csv
import json
import sqlite3

from pathlib import Path

import numpy as np

from ...core.contract import SEG_OFFSETS, MatchResult, MatchResponse
from ...primitives.normalizer.normalizer import Normalizer
from ...engine.trie_index import TrieIndex
from ...engine.bloom_index import BloomIndex
from ...engine.inverted_index import InvertedIndex
from ...engine.bbox_recall import BBoxIndex, DEFAULT_MARGIN
from ...engine.matcher import recall
from ...engine.permission import (
    UserContext, filter_by_permission, resolve_allowed_kbs,
)
from ...engine.reranker import rerank as rerank_func, RerankResult
from .bm25_adapter import BM25Adapter, NullBM25Adapter


class MatchEngine:
    """匹配引擎：启动时加载索引，运行时执行匹配管道。"""

    def __init__(
        self,
        data_dir: Path,
        db_conn: sqlite3.Connection,
        space_version: str = "v1.0",
        text_norm_version: str = "tn-v1.0",
        active_dims: int = 64,
        primary_metric: str = "euclidean",
        dtw_mode: str = "subsequence",
        bm25_adapter: BM25Adapter | None = None,
        kb_id: str = "kb-eval",
        recall_mode: str = "bbox",
        bbox_margin: float = DEFAULT_MARGIN,
        bbox_dim_selection: str = "dynamic",
        bbox_n_dims: int = 3,
        bbox_min_hit_ratio: float = 0.5,
    ):
        self.db_conn = db_conn
        self.space_version = space_version
        self.text_norm_version = text_norm_version
        self.active_dims = active_dims
        self.primary_metric = primary_metric
        self.dtw_mode = dtw_mode
        self.kb_id = kb_id
        self.recall_mode = recall_mode
        self.bbox_margin = bbox_margin
        self.bbox_dim_selection = bbox_dim_selection
        self.bbox_n_dims = bbox_n_dims
        self.bbox_min_hit_ratio = bbox_min_hit_ratio
        self.bm25_adapter: BM25Adapter = bm25_adapter if bm25_adapter is not None else NullBM25Adapter()
        self.normalizer = Normalizer(skip_punctuation=True)

        self.char_id_map: dict[str, str] = {}
        self.char_coord_map: dict[str, np.ndarray] = {}
        self._load_char_data(data_dir)

        self.trie_index = TrieIndex()
        self.bloom_index = BloomIndex()
        self.inverted_index = InvertedIndex()
        self.bbox_index: BBoxIndex | None = None

        self._build_indices()

        if self.recall_mode == "bbox":
            self.bbox_index = BBoxIndex(
                db_conn=self.db_conn,
                char_coord_map=self.char_coord_map,
                margin=self.bbox_margin,
                dim_selection=self.bbox_dim_selection,
                n_dims=self.bbox_n_dims,
                min_hit_ratio=self.bbox_min_hit_ratio,
            )
        else:
            self.bbox_index = None


    def _load_char_data(self, data_dir: Path) -> None:
        """加载 char_id_map.csv 和 char_coordinate.csv。"""
        id_path = data_dir / "char_id_map.csv"
        with open(id_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.char_id_map[row["char"]] = row["coord_id"]

        coord_path = data_dir / "char_coordinate.csv"
        with open(coord_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ch = row["char"]
                coords = [float(x) for x in row["coord_full"].split(";")]
                self.char_coord_map[ch] = np.array(coords, dtype=np.float32)

    def _build_indices(self) -> None:
        """从 DB 加载所有条目，构建 Trie 和 Bloom 索引。"""
        self._rebuild_indices()

    def rebuild_indices(self) -> None:
        """重建内存索引（Trie/Bloom/Inverted）。

        在 index() 写入 DB 后调用，确保后续 match() 能召回新条目。
        """
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        cursor = self.db_conn.execute(
            "SELECT entry_id, kb_id, id_sequence FROM kb_entry"
        )
        entries: list[tuple[str, str, list[str]]] = []
        for row in cursor:
            entry_id, kb_id, id_seq_json = row[0], row[1], row[2]
            id_seq = json.loads(id_seq_json)
            entries.append((entry_id, kb_id, id_seq))

        self.trie_index.build_from_entries(entries)
        self.bloom_index.build_from_entries(entries)
        self.inverted_index.build_from_entries(entries)

        if self.bbox_index is not None:
            self.bbox_index.rebuild()



    def _encode_query(
        self, norm_text: str,
    ) -> tuple[list[str], list[np.ndarray], list[str]]:
        """编码查询文本为 ID 序列和坐标序列。"""
        placeholder_id = "??" * 10 + "?"
        zero_coord = np.zeros(192, dtype=np.float32)

        query_ids: list[str] = []
        query_coords: list[np.ndarray] = []
        uncovered: list[str] = []

        for ch in norm_text:
            if ch in self.char_id_map:
                query_ids.append(self.char_id_map[ch])
                query_coords.append(self.char_coord_map.get(ch, zero_coord))
            else:
                query_ids.append(placeholder_id)
                query_coords.append(zero_coord)
                uncovered.append(ch)

        return query_ids, query_coords, uncovered

    def _load_entry_coords(
        self, entry_ids: list[str],
    ) -> dict[str, list[np.ndarray]]:
        """从 DB 按需加载候选条目的坐标序列。

        坐标通过 char_coord_map 重算（内存坐标重算方案），
        不从 DB 读取浮点数，保证跨平台一致性。
        内存中不预缓存条目坐标，仅按需读取。
        """
        if not entry_ids:
            return {}

        placeholders = ",".join("?" for _ in entry_ids)
        cursor = self.db_conn.execute(
            f"SELECT entry_id, content_text FROM kb_entry "
            f"WHERE entry_id IN ({placeholders})",
            entry_ids,
        )

        result: dict[str, list[np.ndarray]] = {}
        zero_coord = np.zeros(192, dtype=np.float32)
        for row in cursor:
            eid, content_text = row[0], row[1]
            result[eid] = [
                self.char_coord_map.get(ch, zero_coord)
                for ch in content_text
            ]
        return result

    def match(
        self,
        query_text: str,
        user: UserContext | None = None,
        top_k: int = 10,
        top_n: int = 200,
        scenario: str = "text",
    ) -> MatchResponse:
        """执行完整匹配管道。

        Args:
            scenario: "text"（默认，走路径1）| "code"（走 BM25 适配器）| "cross_entry"（走 BM25 适配器）。
        """
        if scenario == "code":
            return self._match_bm25(query_text, user, top_k)
        elif scenario == "cross_entry":
            return self._match_bm25(query_text, user, top_k)
        elif scenario == "text":
            return self._match_path1(query_text, user, top_k, top_n)
        else:
            raise ValueError(f"无效的 scenario: {scenario!r}，可选值: 'text' | 'code' | 'cross_entry'")

    def _match_bm25(
        self,
        query_text: str,
        user: UserContext | None,
        top_k: int,
    ) -> MatchResponse:
        """BM25 路由（scenario="code" 或 "cross_entry"）。"""
        user_context: dict = {}
        if user is not None:
            user_context = {
                "user_id": user.user_id,
                "level": user.level,
                "roles": list(user.roles),
                "dept": user.dept,
            }

        raw_results = self.bm25_adapter.search(
            query=query_text,
            kb_id=self.kb_id,
            top_k=top_k,
            user_context=user_context,
        )

        if not raw_results:
            return MatchResponse(
                query_raw=query_text,
                query_normalized=query_text,
                uncovered_chars=[],
                results=[],
                total_candidates=0,
            )

        entry_ids = [eid for eid, _ in raw_results]
        scores = [score for _, score in raw_results]

        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score
        eps = 1e-12

        eid_to_text: dict[str, str] = {}
        placeholders = ",".join("?" for _ in entry_ids)
        cursor = self.db_conn.execute(
            f"SELECT entry_id, content_text FROM kb_entry "
            f"WHERE entry_id IN ({placeholders})",
            entry_ids,
        )
        for row in cursor:
            eid_to_text[row[0]] = row[1]

        match_results: list[MatchResult] = []
        for rank, (eid, score) in enumerate(raw_results, 1):
            normalized = (score - min_score) / (score_range + eps)
            distance = -normalized
            match_results.append(MatchResult(
                entry_id=eid,
                content_text=eid_to_text.get(eid, ""),
                distance_primary=distance,
                distance_euclidean=distance,
                distance_cosine=0.0,
                rank=rank,
                entry_match_start=0,
                entry_match_end=0,
                kb_id=self.kb_id,
            ))

        return MatchResponse(
            query_raw=query_text,
            query_normalized=query_text,
            uncovered_chars=[],
            results=match_results,
            total_candidates=len(raw_results),
        )

    def _match_path1(
        self,
        query_text: str,
        user: UserContext | None,
        top_k: int,
        top_n: int,
    ) -> MatchResponse:
        """路径1 匹配（scenario="text"）。"""
        norm_result = self.normalizer.normalize(query_text)
        norm_text = norm_result.text

        query_ids, query_coords, uncovered = self._encode_query(norm_text)

        if not query_ids or user is None:
            allowed_kbs = None
        else:
            allowed_kbs = resolve_allowed_kbs(user, self.db_conn)

        if self.recall_mode == "bbox" and self.bbox_index is not None:
            fused = self.bbox_index.query(
                query_coords, allowed_kbs=allowed_kbs, top_n=top_n,
            )
            matched_pos: dict[str, list[int]] = {}
        else:
            fused, matched_pos = recall(
                query_ids, top_n=top_n,
                allowed_kbs=allowed_kbs,
                trie_index=self.trie_index,
                bloom_index=self.bloom_index,
                inverted_index=self.inverted_index,
                db_conn=self.db_conn,
            )

        if user is not None:
            fused = filter_by_permission(fused, user, self.db_conn)


        entry_coords = self._load_entry_coords([eid for eid, _ in fused])

        rerank_results = rerank_func(
            query_coords, fused, entry_coords,
            entry_matched_pos=matched_pos,
            primary=self.primary_metric,
            active_dims=self.active_dims,
            top_k=top_k,
            dtw_mode=self.dtw_mode,
        )

        eid_to_text: dict[str, str] = {}
        if rerank_results:
            eids = [r.entry_id for r in rerank_results]
            placeholders = ",".join("?" for _ in eids)
            cursor = self.db_conn.execute(
                f"SELECT entry_id, content_text FROM kb_entry "
                f"WHERE entry_id IN ({placeholders})",
                eids,
            )
            for row in cursor:
                eid_to_text[row[0]] = row[1]

        match_results: list[MatchResult] = []
        for rank, r in enumerate(rerank_results, 1):
            if r.skipped:
                continue
            match_results.append(MatchResult(
                entry_id=r.entry_id,
                content_text=eid_to_text.get(r.entry_id, ""),
                distance_primary=r.distance_primary,
                distance_euclidean=r.distance_euclidean,
                distance_cosine=r.distance_cosine,
                rank=rank,
                entry_match_start=r.entry_match_start,
                entry_match_end=r.entry_match_end,
                kb_id=self.kb_id,
            ))

        return MatchResponse(
            query_raw=query_text,
            query_normalized=norm_text,
            uncovered_chars=uncovered,
            results=match_results,
            total_candidates=len(fused),
        )