"""韩语 SDK 客户端（KoreanCoordMatchClient）。

基于 JapaneseCoordMatchClient 的结构，替换为韩语组件：
  - KoreanNormalizer 替代中文/英文/日文 Normalizer
  - KoreanTokenizer 替代中文字级/英文单词级/日文词级切分
  - 韩语数据文件（ko_word_id_map.csv / ko_word_coordinate.csv）
  - KoreanMatchEngine 替代中文/英文/日文 MatchEngine

用法:
    from coordmatch.sdk.ko_python import KoreanCoordMatchClient

    client = KoreanCoordMatchClient()
    client.index("kb1", ["품질보증", "계약위반책임"])
    results = client.match("품질")
"""

from __future__ import annotations
import sqlite3
import csv
import hashlib
from pathlib import Path

from ..core.config import get_data_dir
from ..storage.schema import init_db
from ..storage.store import Store
from ..primitives.normalizer.normalizers.ko import KoreanNormalizer
from ..primitives.tokenizers.ko import KoreanTokenizer
from ..service.api.ko_match import KoreanMatchEngine
from ..core.contract import SEG_OFFSETS
from ..engine.bloom_index import compute_ngram_bloom


class KoreanIndexer:
    """韩语索引器：音节级 ID 生成 + 写入 DB。"""

    def __init__(
        self,
        store: Store,
        word_id_map: dict[str, str],
        space_version: str,
        text_norm_version: str,
    ):
        self.store = store
        self.word_id_map = word_id_map
        self.space_version = space_version
        self.text_norm_version = text_norm_version
        self.tokenizer = KoreanTokenizer()

    def index_entry(
        self,
        entry_id: str,
        kb_id: str,
        norm_text: str,
        raw_text: str,
        norm_offset_map: list[dict],
    ) -> None:
        """索引单个韩语条目。"""
        tokens = self.tokenizer.tokenize(norm_text)
        id_sequence = []
        uncovered_count = 0

        for token in tokens:
            if token in self.word_id_map:
                id_sequence.append(self.word_id_map[token])
            else:
                id_sequence.append("??" * 10 + "?")
                uncovered_count += 1

        quality_flag = "degraded" if uncovered_count > 0 else "normal"
        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

        self.store.insert_kb_entry(
            entry_id=entry_id,
            kb_id=kb_id,
            content_text=norm_text,
            content_raw=raw_text,
            content_hash=content_hash,
            norm_offset_map=norm_offset_map,
            coord_seq_ref="",
            id_sequence=id_sequence,
            space_version=self.space_version,
            text_norm_version=self.text_norm_version,
            quality_flag=quality_flag,
        )

        for pos, token in enumerate(tokens):
            if token in self.word_id_map:
                coord_id = self.word_id_map[token]
                s_start, s_end = SEG_OFFSETS["S"]
                s_code = coord_id[s_start:s_end]
                self.store.insert_seg_inverted("S", s_code, entry_id, pos)
            self.store.insert_entry_char_set(entry_id, token)

        for n in (2, 3):
            sig = compute_ngram_bloom(id_sequence, n)
            self.store.insert_ngram_signature(entry_id, n, sig.tobytes())


class KoreanCoordMatchClient:
    """coordmatch 韩语 Python SDK（Library 模式）。"""

    def __init__(self, db_path: str | Path = "coordmatch_ko.db"):
        self._data_dir = get_data_dir()
        self._conn = init_db(db_path)
        self._store = Store(self._conn)

        self._word_id_map: dict[str, str] = {}
        id_path = self._data_dir / "ko" / "ko_word_id_map.csv"
        with open(id_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self._word_id_map[row["word"]] = row["coord_id"]

        self._normalizer = KoreanNormalizer(skip_punctuation=True)
        self._indexer = KoreanIndexer(
            self._store, self._word_id_map, "v1.0", "tn-ko-v1.0",
        )
        self._engine = KoreanMatchEngine(self._data_dir, self._conn)

    def index(self, kb_id: str, texts: list[str]) -> int:
        """索引文本列表，返回成功条数。"""
        count = 0
        for i, text in enumerate(texts):
            norm = self._normalizer.normalize(text)
            entry_id = f"{kb_id}_doc_{i:06d}"
            self._indexer.index_entry(
                entry_id, kb_id, norm.text, text, norm.offset_map.to_list(),
            )
            count += 1
        self._store.commit()
        self._engine.rebuild_indices()
        return count

    def match(
        self, query: str, top_k: int = 10, scenario: str = "text",
    ):
        """查询匹配。"""
        return self._engine.match(query, top_k=top_k, scenario=scenario)

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()