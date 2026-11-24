"""英文匹配引擎（EnglishMatchEngine）。

基于 MatchEngine 的结构，替换数据源和归一化器为英文版本。
遵循 Phase 1 原则：向后兼容，不修改现有中文代码。

数据源：
  - en_word_id_map.csv → word_id_map（单词→ID映射）
  - en_word_coordinate.csv → word_coord_map（单词→坐标映射）
  - EnglishNormalizer 替代中文 Normalizer
  - EnglishTokenizer 替代中文字级遍历
"""

from __future__ import annotations
import csv
import json
import sqlite3
from pathlib import Path

import numpy as np

from ...core.contract import SEG_OFFSETS, MatchResult, MatchResponse
from ...primitives.normalizer.normalizers.en import EnglishNormalizer
from ...primitives.tokenizers.en import EnglishTokenizer
from ...engine.trie_index import TrieIndex
from ...engine.bloom_index import BloomIndex
from ...engine.inverted_index import InvertedIndex
from ...engine.matcher import recall
from ...engine.permission import (
    UserContext, filter_by_permission, resolve_allowed_kbs,
)
from ...engine.reranker import rerank as rerank_func


class EnglishMatchEngine:
    """英文匹配引擎：启动时加载英文索引，运行时执行匹配管道。"""

    def __init__(
        self,
        data_dir: Path,
        db_conn: sqlite3.Connection,
        space_version: str = "v1.0",
        text_norm_version: str = "tn-en-v1.0",
        active_dims: int = 64,
        primary_metric: str = "euclidean",
        dtw_mode: str = "subsequence",
        kb_id: str = "kb-eval",
    ):
        self.db_conn = db_conn
        self.space_version = space_version
        self.text_norm_version = text_norm_version
        self.active_dims = active_dims
        self.primary_metric = primary_metric
        self.dtw_mode = dtw_mode
        self.kb_id = kb_id
        self.normalizer = EnglishNormalizer(skip_punctuation=True)
        self.tokenizer = EnglishTokenizer()

        self.word_id_map: dict[str, str] = {}
        self.word_coord_map: dict[str, np.ndarray] = {}
        self._load_word_data(data_dir)

        self.trie_index = TrieIndex()
        self.bloom_index = BloomIndex()
        self.inverted_index = InvertedIndex()
        self._build_indices()

    def _load_word_data(self, data_dir: Path) -> None:
        """加载 en_word_id_map.csv 和 en_word_coordinate.csv。"""
        id_path = data_dir / "en" / "en_word_id_map.csv"
        with open(id_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.word_id_map[row["word"]] = row["coord_id"]

        coord_path = data_dir / "en" / "en_word_coordinate.csv"
        with open(coord_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                word = row["word"]
                coords = [float(x) for x in row["coord_full"].split(";")]
                self.word_coord_map[word] = np.array(coords, dtype=np.float32)

    def _build_indices(self) -> None:
        self._rebuild_indices()

    def rebuild_indices(self) -> None:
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

    def _encode_query(
        self, norm_text: str,
    ) -> tuple[list[str], list[np.ndarray], list[str]]:
        """编码查询文本为 ID 序列和坐标序列。

        英文使用单词级切分（EnglishTokenizer），而非中文字级遍历。
        """
        placeholder_id = "??" * 10 + "?"
        zero_coord = np.zeros(192, dtype=np.float32)

        tokens = self.tokenizer.tokenize(norm_text)

        query_ids: list[str] = []
        query_coords: list[np.ndarray] = []
        uncovered: list[str] = []

        for token in tokens:
            token_lower = token.lower()
            if token_lower in self.word_id_map:
                query_ids.append(self.word_id_map[token_lower])
                query_coords.append(
                    self.word_coord_map.get(token_lower, zero_coord)
                )
            else:
                query_ids.append(placeholder_id)
                query_coords.append(zero_coord)
                uncovered.append(token)

        return query_ids, query_coords, uncovered

    def _load_entry_coords(
        self, entry_ids: list[str],
    ) -> dict[str, list[np.ndarray]]:
        """从 DB 按需加载候选条目的坐标序列。

        英文条目的 content_text 是归一化后的空格分隔单词序列，
        通过 EnglishTokenizer 切分后查 word_coord_map 获取坐标。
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
            tokens = self.tokenizer.tokenize(content_text)
            result[eid] = [
                self.word_coord_map.get(t.lower(), zero_coord)
                for t in tokens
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
        """执行完整匹配管道（英文版）。"""
        if scenario != "text":
            raise ValueError(
                f"EnglishMatchEngine 仅支持 scenario='text'，收到: {scenario!r}"
            )
        return self._match_path1(query_text, user, top_k, top_n)

    def _match_path1(
        self,
        query_text: str,
        user: UserContext | None,
        top_k: int,
        top_n: int,
    ) -> MatchResponse:
        """路径1 匹配（英文版）。"""
        norm_result = self.normalizer.normalize(query_text)
        norm_text = norm_result.text

        query_ids, query_coords, uncovered = self._encode_query(norm_text)

        if not query_ids or user is None:
            allowed_kbs = None
        else:
            allowed_kbs = resolve_allowed_kbs(user, self.db_conn)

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
            ))

        return MatchResponse(
            query_raw=query_text,
            query_normalized=norm_text,
            uncovered_chars=uncovered,
            results=match_results,
            total_candidates=len(fused),
        )