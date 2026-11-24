"""SDK Python 模式：Library 直接调用。

用法:
    from coordmatch.sdk.python import CoordMatchClient

    client = CoordMatchClient()  # 默认 SQLite
    client.index("kb1", ["甲方提供产品保修期", "乙方承担违约责任"])
    results = client.match("曱方提供产品保修期")  # 繁体变体

    # 分片模式
    client.build_sharded("kb1", "./docs/", "./kb_dir/")
    client.load_knowledge_base("./kb_dir/")
    results = client.match_sharded("甲方提供产品保修期")
"""

from __future__ import annotations
import sqlite3
from pathlib import Path

from ..core.config import get_data_dir
from ..storage.schema import init_db
from ..storage.store import Store
from ..engine.indexer import Indexer
from ..primitives.normalizer.normalizer import Normalizer
from ..service.api.match import MatchEngine
from ..sharding import MultiShardEngine
from ..sharing import KnowledgeBaseManager, CKBExporter, CKBImporter


class CoordMatchClient:
    """coordmatch Python SDK（Library 模式）。"""

    def __init__(self, db_path: str | Path = "coordmatch.db"):
        self._data_dir = get_data_dir()
        self._conn = init_db(db_path)
        self._store = Store(self._conn)
        self._char_id_map = Indexer.load_char_id_map(self._data_dir / "char_id_map.csv")
        self._normalizer = Normalizer(skip_punctuation=True)
        self._indexer = Indexer(self._store, self._char_id_map, "v1.0", "tn-v1.0")
        self._engine = MatchEngine(self._data_dir, self._conn)
        self._sharded_engine: MultiShardEngine | None = None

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

    def build_sharded(
        self, kb_id: str, input_dir: str | Path, kb_dir: str | Path,
        threshold: int = 50000,
    ) -> list[str]:
        """构建分片知识库，返回新创建的 shard_id 列表。"""
        input_path = Path(input_dir)
        files = sorted(input_path.glob("*.txt")) if input_path.is_dir() else [input_path]
        manager = KnowledgeBaseManager(
            kb_dir=Path(kb_dir), data_dir=self._data_dir,
            kb_id=kb_id, shard_threshold=threshold,
        )
        return manager.add_files(files)

    def load_knowledge_base(
        self, kb_dir: str | Path, max_workers: int = 4,
    ) -> int:
        """加载分片知识库到多分片引擎，返回加载的分片数。"""
        from ..sharing.catalog import Catalog

        if self._sharded_engine is not None:
            self._sharded_engine.close()
        self._sharded_engine = MultiShardEngine(
            data_dir=self._data_dir, max_workers=max_workers,
        )

        kb_dir_path = Path(kb_dir)
        catalog_path = kb_dir_path / "catalog.json"
        kb_id = ""
        if catalog_path.exists():
            catalog = Catalog.load(catalog_path)
            kb_id = catalog.kb_id

        shards_dir = kb_dir_path / "shards"
        count = 0
        for db_path in sorted(shards_dir.glob("shard_*.db")):
            shard_id = db_path.stem
            self._sharded_engine.add_shard(db_path, shard_id, kb_id)
            count += 1
        return count

    def attach_shard(
        self, db_path: str | Path, shard_id: str, kb_id: str,
    ) -> None:
        """挂载单个分片到多分片引擎。"""
        if self._sharded_engine is None:
            self._sharded_engine = MultiShardEngine(data_dir=self._data_dir)
        self._sharded_engine.add_shard(Path(db_path), shard_id, kb_id)

    def match_sharded(
        self, query: str, top_k: int = 10,
    ):
        """分片知识库查询。需先调用 load_knowledge_base 或 attach_shard。"""
        if self._sharded_engine is None:
            raise RuntimeError("未加载分片知识库，请先调用 load_knowledge_base")
        return self._sharded_engine.match(query, top_k=top_k)

    def export_ckb(
        self, kb_dir: str | Path, output_path: str | Path,
        name: str = "", version: str = "1.0.0",
        description: str = "", author: str = "",
    ) -> Path:
        """导出知识库为 .ckb 包。"""
        return CKBExporter.export(
            kb_dir=Path(kb_dir), output_path=Path(output_path),
            name=name, version=version, description=description, author=author,
            data_dir=self._data_dir,
        )

    def import_ckb(
        self, ckb_path: str | Path, output_dir: str | Path,
    ):
        """导入 .ckb 包。"""
        return CKBImporter.import_(
            ckb_path=Path(ckb_path), output_kb_dir=Path(output_dir),
            data_dir=self._data_dir,
        )

    def close(self):
        if self._sharded_engine is not None:
            self._sharded_engine.close()
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()