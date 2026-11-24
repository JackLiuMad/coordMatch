"""ShardEngine：单分片引擎，封装一个 .db 的索引和查询。

线程安全设计：
- SQLite 连接用 check_same_thread=False 创建，允许跨线程使用
- recall() 仅访问内存索引（Trie/Bloom/Inverted），无 DB 访问，天然线程安全
- load_entry_coords() / get_entry_text() 访问 DB，用 threading.Lock 串行化
- 每个 ShardEngine 实例拥有独立连接，MultiShardEngine 中各分片并发查询不共享连接
"""

from __future__ import annotations
import csv
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

from ..core.contract import SEG_OFFSETS
from ..primitives.normalizer.normalizer import Normalizer
from ..engine.trie_index import TrieIndex
from ..engine.bloom_index import BloomIndex
from ..engine.inverted_index import InvertedIndex
from ..engine.bbox_recall import BBoxIndex, DEFAULT_MARGIN
from ..engine.matcher import recall as recall_func
from ..engine.reranker import rerank as rerank_func, RerankResult


class ShardEngine:
    """单分片引擎：管理一个 .db 的索引和查询。

    每个分片对应一个 ShardEngine 实例。
    内存索引（Trie/Bloom/Inverted）在 __init__ 时构建，查询时只读。
    DB 连接用 check_same_thread=False，配合 Lock 保证线程安全。
    """

    def __init__(
        self,
        db_path: Path,
        shard_id: str,
        kb_id: str,
        data_dir: Path | None = None,
        space_version: str = "v1.0",
        text_norm_version: str = "tn-v1.0",
        active_dims: int = 64,
        primary_metric: str = "euclidean",
        dtw_mode: str = "subsequence",
        char_id_map: dict[str, str] | None = None,
        char_coord_map: dict[str, np.ndarray] | None = None,
        recall_mode: str = "bbox",
        bbox_margin: float = DEFAULT_MARGIN,
        bbox_dim_selection: str = "dynamic",
        bbox_n_dims: int = 3,
        bbox_min_hit_ratio: float = 0.5,
        bbox_min_hit_strategy: str = "fixed",
    ):
        self.db_path = Path(db_path)
        self.shard_id = shard_id
        self.kb_id = kb_id
        self.space_version = space_version
        self.text_norm_version = text_norm_version
        self.active_dims = active_dims
        self.primary_metric = primary_metric
        self.dtw_mode = dtw_mode
        self.recall_mode = recall_mode
        self.bbox_margin = bbox_margin
        self.bbox_dim_selection = bbox_dim_selection
        self.bbox_n_dims = bbox_n_dims
        self.bbox_min_hit_ratio = bbox_min_hit_ratio
        self.bbox_min_hit_strategy = bbox_min_hit_strategy

        self._db_conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False
        )
        self._db_conn.execute("PRAGMA synchronous=OFF")
        self._db_conn.execute("PRAGMA journal_mode=MEMORY")
        self._db_conn.execute("PRAGMA temp_store=MEMORY")
        self._db_conn.execute("PRAGMA cache_size=-64000")
        self._db_lock = threading.Lock()

        if char_id_map is not None and char_coord_map is not None:
            self.char_id_map = char_id_map
            self.char_coord_map = char_coord_map
        else:
            self.char_id_map: dict[str, str] = {}
            self.char_coord_map: dict[str, np.ndarray] = {}
            self._load_char_data(data_dir or Path("./data"))

        self.normalizer = Normalizer(skip_punctuation=True)

        self.trie_index = TrieIndex()
        self.bloom_index = BloomIndex()
        self.inverted_index = InvertedIndex()
        self.bbox_index: BBoxIndex | None = None
        self._build_indices()

        if self.recall_mode == "bbox":
            self.bbox_index = BBoxIndex(
                db_conn=self._db_conn,
                char_coord_map=self.char_coord_map,
                margin=self.bbox_margin,
                dim_selection=self.bbox_dim_selection,
                n_dims=self.bbox_n_dims,
                min_hit_ratio=self.bbox_min_hit_ratio,
                min_hit_strategy=self.bbox_min_hit_strategy,
            )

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

    def _build_indices(self) -> None:
        with self._db_lock:
            cursor = self._db_conn.execute(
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


    @property
    def entry_count(self) -> int:
        with self._db_lock:
            cursor = self._db_conn.execute("SELECT COUNT(*) FROM kb_entry")
            return cursor.fetchone()[0]

    def encode_query(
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

    def recall(
        self,
        query_ids: list[str],
        top_n: int = 200,
        query_coords: list[np.ndarray] | None = None,
    ) -> tuple[list[tuple[str, float]], dict[str, list[int]]]:
        """单分片召回（bbox 或四路召回）。

        bbox 模式仅访问内存索引，线程安全。
        四路召回模式仅访问内存索引，线程安全。
        Returns:
            ([(entry_id, fused_score), ...], {entry_id → matched_positions})
        """
        if self.bbox_index is not None and query_coords is not None:
            fused = self.bbox_index.query(
                query_coords, allowed_kbs=None, top_n=top_n,
            )
            matched_pos: dict[str, list[int]] = {}
            return fused, matched_pos

        fused, matched_pos = recall_func(
            query_ids, top_n=top_n,
            allowed_kbs=None,
            trie_index=self.trie_index,
            bloom_index=self.bloom_index,
            inverted_index=self.inverted_index,
            db_conn=None,
        )
        return fused, matched_pos

    def load_entry_coords(
        self, entry_ids: list[str],
    ) -> dict[str, list[np.ndarray]]:
        """从 DB 按需加载候选条目的坐标序列（线程安全）。

        坐标通过 char_coord_map 重算（内存坐标重算方案），
        不从 DB 读取浮点数，保证跨平台一致性。
        内存中不预缓存条目坐标，仅按需读取。
        """
        if not entry_ids:
            return {}

        with self._db_lock:
            placeholders = ",".join("?" for _ in entry_ids)
            cursor = self._db_conn.execute(
                f"SELECT entry_id, content_text FROM kb_entry "
                f"WHERE entry_id IN ({placeholders})",
                entry_ids,
            )
            rows = cursor.fetchall()

        result: dict[str, list[np.ndarray]] = {}
        zero_coord = np.zeros(192, dtype=np.float32)
        for eid, content_text in rows:
            result[eid] = [
                self.char_coord_map.get(ch, zero_coord)
                for ch in content_text
            ]
        return result

    def load_entry_coords_and_text(
        self, entry_ids: list[str],
    ) -> tuple[dict[str, list[np.ndarray]], dict[str, str]]:
        """从 DB 按需加载坐标序列和文本（线程安全）。

        坐标通过 char_coord_map 重算（内存坐标重算方案）。
        """
        if not entry_ids:
            return {}, {}

        with self._db_lock:
            placeholders = ",".join("?" for _ in entry_ids)
            cursor = self._db_conn.execute(
                f"SELECT entry_id, content_text FROM kb_entry "
                f"WHERE entry_id IN ({placeholders})",
                entry_ids,
            )
            rows = cursor.fetchall()

        coords_map: dict[str, list[np.ndarray]] = {}
        text_map: dict[str, str] = {}
        zero_coord = np.zeros(192, dtype=np.float32)
        for eid, content_text in rows:
            coords_map[eid] = [
                self.char_coord_map.get(ch, zero_coord)
                for ch in content_text
            ]
            text_map[eid] = content_text
        return coords_map, text_map

    def get_entry_text(self, entry_ids: list[str]) -> dict[str, str]:
        """批量加载条目文本（线程安全）。"""
        if not entry_ids:
            return {}

        with self._db_lock:
            placeholders = ",".join("?" for _ in entry_ids)
            cursor = self._db_conn.execute(
                f"SELECT entry_id, content_text FROM kb_entry "
                f"WHERE entry_id IN ({placeholders})",
                entry_ids,
            )
            return {row[0]: row[1] for row in cursor.fetchall()}

    def get_entry_source_files(self, entry_ids: list[str]) -> dict[str, str]:
        """批量查询条目的来源文件名（线程安全）。

        Returns:
            {entry_id → source_file}，无 kb_file 表或条目无 file_id 时返回空字符串。
        """
        if not entry_ids:
            return {}

        with self._db_lock:
            try:
                placeholders = ",".join("?" for _ in entry_ids)
                cursor = self._db_conn.execute(
                    f"""SELECT ke.entry_id, kf.source_file
                        FROM kb_entry ke
                        LEFT JOIN kb_file kf ON ke.file_id = kf.file_id
                        WHERE ke.entry_id IN ({placeholders})""",
                    entry_ids,
                )
                return {row[0]: (row[1] or "") for row in cursor.fetchall()}
            except sqlite3.OperationalError:
                return {eid: "" for eid in entry_ids}

    def rerank(
        self,
        query_coords: list[np.ndarray],
        candidates: list[tuple[str, float]],
        entry_coords: dict[str, list[np.ndarray]],
        matched_pos: dict[str, list[int]],
        top_k: int = 10,
    ) -> list[RerankResult]:
        """单分片 DTW 精排。"""
        return rerank_func(
            query_coords, candidates, entry_coords,
            entry_matched_pos=matched_pos,
            primary=self.primary_metric,
            active_dims=self.active_dims,
            top_k=top_k,
            dtw_mode=self.dtw_mode,
        )

    def close(self) -> None:
        with self._db_lock:
            self._db_conn.close()