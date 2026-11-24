"""MultiShardEngine：多分片并发 Score 融合查询引擎。

架构：
- 管理多个 ShardEngine 实例（每分片一个）
- 召回阶段：ThreadPoolExecutor 并发各分片召回（仅访问内存索引，线程安全）
- 融合阶段：合并候选集，ID 隔离（kb_id:shard_id:entry_id），全局 min-max 归一化
- 精排阶段：统一 DTW 精排（坐标从各分片加载）
- 结果标注：MatchResult 含 kb_id / shard_id / source_file

与远程联邦检索（RRF 融合）物理隔离：本引擎只管本地分片 Score 融合。
"""

from __future__ import annotations
import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, replace as dataclasses_replace
from pathlib import Path

import numpy as np

from ..core.contract import MatchResult, MatchResponse
from ..primitives.normalizer.normalizer import Normalizer
from ..engine.bbox_recall import DEFAULT_MARGIN
from ..engine.reranker import rerank as rerank_func
from .shard_engine import ShardEngine


@dataclass(frozen=True)
class _MergedCandidate:
    """跨分片合并后的候选。"""
    isolated_id: str           # {kb_id}:{shard_id}:{entry_id}
    raw_entry_id: str          # 原始 entry_id
    kb_id: str
    shard_id: str
    score: float               # 分片内归一化后的 score
    matched_pos: list[int]


class MultiShardEngine:
    """多分片引擎：跨分片 Score 融合查询。

    用法：
        engine = MultiShardEngine(data_dir=data_dir)
        engine.add_shard("shard_0001.db", "shard_0001", "kb-civil-law")
        engine.add_shard("shard_0002.db", "shard_0002", "kb-civil-law")
        response = engine.match("违约责任", top_k=10)
    """

    def __init__(
        self,
        data_dir: Path | None = None,
        max_workers: int = 4,
        active_dims: int = 64,
        primary_metric: str = "euclidean",
        dtw_mode: str = "subsequence",
        dtw_window: int = 10,
        coarse_top_n: int = 20,
        fragment_radius: int = 100,
        space_version: str = "v1.0",
        text_norm_version: str = "tn-v1.0",
        recall_mode: str = "bbox",
        bbox_margin: float = DEFAULT_MARGIN,
        bbox_dim_selection: str = "dynamic",
        bbox_n_dims: int = 3,
        bbox_min_hit_ratio: float = 0.5,
        bbox_min_hit_strategy: str = "fixed",
    ):
        self.data_dir = data_dir or Path("./data")
        self.max_workers = max_workers
        self.active_dims = active_dims
        self.primary_metric = primary_metric
        self.dtw_mode = dtw_mode
        self.dtw_window = dtw_window
        self.coarse_top_n = coarse_top_n
        self.fragment_radius = fragment_radius
        self.space_version = space_version
        self.text_norm_version = text_norm_version
        self.recall_mode = recall_mode
        self.bbox_margin = bbox_margin
        self.bbox_dim_selection = bbox_dim_selection
        self.bbox_n_dims = bbox_n_dims
        self.bbox_min_hit_ratio = bbox_min_hit_ratio
        self.bbox_min_hit_strategy = bbox_min_hit_strategy

        self._shards: dict[str, ShardEngine] = {}
        self._shards_lock = threading.Lock()

        self.char_id_map: dict[str, str] = {}
        self.char_coord_map: dict[str, np.ndarray] = {}
        self._char_data_loaded = False

        self.normalizer = Normalizer(skip_punctuation=True)
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def _ensure_char_data(self) -> None:
        if not self._char_data_loaded:
            self._load_char_data(self.data_dir)
            self._char_data_loaded = True

    def _load_char_data(self, data_dir: Path) -> None:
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

    def add_shard(
        self, db_path: Path | str, shard_id: str, kb_id: str,
    ) -> ShardEngine:
        """挂载一个分片 .db 文件。

        char_id_map / char_coord_map 由 MultiShardEngine 统一加载并共享，
        避免每个分片重复加载 ~12MB 数据。
        """
        self._ensure_char_data()

        shard = ShardEngine(
            db_path=Path(db_path),
            shard_id=shard_id,
            kb_id=kb_id,
            data_dir=self.data_dir,
            space_version=self.space_version,
            text_norm_version=self.text_norm_version,
            active_dims=self.active_dims,
            primary_metric=self.primary_metric,
            dtw_mode=self.dtw_mode,
            char_id_map=self.char_id_map,
            char_coord_map=self.char_coord_map,
            recall_mode=self.recall_mode,
            bbox_margin=self.bbox_margin,
            bbox_dim_selection=self.bbox_dim_selection,
            bbox_n_dims=self.bbox_n_dims,
            bbox_min_hit_ratio=self.bbox_min_hit_ratio,
            bbox_min_hit_strategy=self.bbox_min_hit_strategy,
        )
        with self._shards_lock:
            self._shards[shard_id] = shard
        return shard

    def remove_shard(self, shard_id: str) -> None:
        """卸载并关闭一个分片。"""
        with self._shards_lock:
            shard = self._shards.pop(shard_id, None)
        if shard is not None:
            shard.close()

    @property
    def shard_count(self) -> int:
        return len(self._shards)

    @property
    def total_entry_count(self) -> int:
        with self._shards_lock:
            return sum(s.entry_count for s in self._shards.values())

    def _encode_query(
        self, norm_text: str,
    ) -> tuple[list[str], list[np.ndarray], list[str]]:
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

    def match(
        self,
        query_text: str,
        top_k: int = 10,
        top_n: int = 40,
    ) -> MatchResponse:
        """跨分片查询：并发召回 → Score 融合 → 统一 DTW 精排。

        Args:
            query_text: 查询文本。
            top_k: 最终返回前 K 个结果。
            top_n: 每分片召回候选数上限。

        Returns:
            MatchResponse，结果中每条 MatchResult 含 kb_id / shard_id。
        """
        with self._shards_lock:
            shards = dict(self._shards)

        if not shards:
            return MatchResponse(
                query_raw=query_text,
                query_normalized=query_text,
                uncovered_chars=[],
                results=[],
                total_candidates=0,
            )

        norm_result = self.normalizer.normalize(query_text)
        norm_text = norm_result.text

        self._ensure_char_data()
        query_ids, query_coords, uncovered = self._encode_query(norm_text)

        if not query_ids:
            return MatchResponse(
                query_raw=query_text,
                query_normalized=norm_text,
                uncovered_chars=uncovered,
                results=[],
                total_candidates=0,
            )

        # ── 阶段1：并发各分片召回 ──────────────────────────────────
        shard_results: dict[str, tuple[list[tuple[str, float]], dict[str, list[int]]]] = {}
        with nullcontext(self._pool) as pool:
            futures = {
                pool.submit(shard.recall, query_ids, top_n, query_coords): sid
                for sid, shard in shards.items()
            }
            for fut in as_completed(futures):
                sid = futures[fut]
                try:
                    shard_results[sid] = fut.result(timeout=10)
                except Exception:
                    shard_results[sid] = ([], {})

        # ── 阶段2：合并候选集 + ID 隔离 ────────────────────────────
        merged: list[_MergedCandidate] = []
        for sid, (fused, matched_pos) in shard_results.items():
            shard = shards[sid]
            kb_id = shard.kb_id
            for entry_id, score in fused:
                isolated_id = f"{kb_id}:{sid}:{entry_id}"
                merged.append(_MergedCandidate(
                    isolated_id=isolated_id,
                    raw_entry_id=entry_id,
                    kb_id=kb_id,
                    shard_id=sid,
                    score=score,
                    matched_pos=matched_pos.get(entry_id, []),
                ))

        if not merged:
            return MatchResponse(
                query_raw=query_text,
                query_normalized=norm_text,
                uncovered_chars=uncovered,
                results=[],
                total_candidates=0,
            )

        # ── 阶段3：全局 min-max 归一化 ─────────────────────────────
        all_scores = [c.score for c in merged]
        global_min = min(all_scores)
        global_max = max(all_scores)
        score_range = global_max - global_min
        eps = 1e-12
        merged = [
            dataclasses_replace(c, score=(c.score - global_min) / (score_range + eps))
            for c in merged
        ]
        merged.sort(key=lambda c: c.score, reverse=True)
        top_candidates = merged[:top_n]

        # ── 阶段4：并行加载各分片候选坐标+文本（单次 DB 查询）──────
        by_shard: dict[str, list[str]] = {}
        for c in top_candidates:
            by_shard.setdefault(c.shard_id, []).append(c.raw_entry_id)

        entry_coords: dict[str, list[np.ndarray]] = {}
        eid_to_text_cache: dict[str, str] = {}
        with nullcontext(self._pool) as pool:
            coord_futures = {}
            for sid, eids in by_shard.items():
                shard = shards[sid]
                fut = pool.submit(shard.load_entry_coords_and_text, eids)
                coord_futures[sid] = fut
            for sid, fut in coord_futures.items():
                try:
                    shard_coords, shard_texts = fut.result(timeout=10)
                    entry_coords.update(shard_coords)
                    eid_to_text_cache.update(shard_texts)
                except Exception:
                    pass

        # ── 阶段5：统一 DTW 精排 ──────────────────────────────────
        candidates_for_rerank = [
            (c.isolated_id, c.score) for c in top_candidates
        ]
        isolated_to_raw = {c.isolated_id: c for c in top_candidates}
        isolated_coords = {
            c.isolated_id: entry_coords.get(c.raw_entry_id, [])
            for c in top_candidates
        }
        isolated_matched_pos = {
            c.isolated_id: c.matched_pos for c in top_candidates
        }

        rerank_results = rerank_func(
            query_coords,
            candidates_for_rerank,
            isolated_coords,
            entry_matched_pos=isolated_matched_pos,
            primary=self.primary_metric,
            active_dims=self.active_dims,
            top_k=top_k,
            dtw_mode=self.dtw_mode,
            dtw_window=self.dtw_window,
            coarse_top_n=self.coarse_top_n,
            fragment_radius=self.fragment_radius,
        )

        # ── 阶段6：加载结果来源文件（文本已在阶段4缓存）────────────
        result_by_shard: dict[str, list[str]] = {}
        for r in rerank_results:
            if r.skipped:
                continue
            c = isolated_to_raw.get(r.entry_id)
            if c is not None:
                result_by_shard.setdefault(c.shard_id, []).append(c.raw_entry_id)

        eid_to_source: dict[str, str] = {}
        with nullcontext(self._pool) as pool:
            source_futures = {}
            for sid, eids in result_by_shard.items():
                shard = shards[sid]
                source_futures[sid] = pool.submit(shard.get_entry_source_files, eids)
            for sid, fut in source_futures.items():
                try:
                    eid_to_source.update(fut.result(timeout=10))
                except Exception:
                    pass

        # ── 阶段7：构建 MatchResult ───────────────────────────────
        match_results: list[MatchResult] = []
        rank = 0
        for r in rerank_results:
            if r.skipped:
                continue
            rank += 1
            c = isolated_to_raw.get(r.entry_id)
            raw_eid = c.raw_entry_id if c is not None else r.entry_id
            match_results.append(MatchResult(
                entry_id=r.entry_id,
                content_text=eid_to_text_cache.get(raw_eid, ""),
                distance_primary=r.distance_primary,
                distance_euclidean=r.distance_euclidean,
                distance_cosine=r.distance_cosine,
                rank=rank,
                entry_match_start=r.entry_match_start,
                entry_match_end=r.entry_match_end,
                kb_id=c.kb_id if c is not None else "",
                shard_id=c.shard_id if c is not None else "",
                source_file=eid_to_source.get(raw_eid, ""),
            ))

        return MatchResponse(
            query_raw=query_text,
            query_normalized=norm_text,
            uncovered_chars=uncovered,
            results=match_results,
            total_candidates=len(merged),
        )

    def close(self) -> None:
        """关闭所有分片连接。"""
        self._pool.shutdown(wait=True)
        with self._shards_lock:
            shards = dict(self._shards)
        for shard in shards.values():
            shard.close()
        self._shards.clear()