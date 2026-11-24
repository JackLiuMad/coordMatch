"""KnowledgeBaseManager：知识库管理器，分片级增量更新。

管理一个知识库目录（catalog.json + shards/）：
- add_files: 新文件 → 新建分片 → 更新 catalog
- update_file: 改文件 → 重建该分片 → 更新 catalog
- remove_file: 删文件 → 删分片 → 更新 catalog

严格禁止条目级动态追加（避开 Bloom 数组扩容无底洞）。
"""

from __future__ import annotations
import json
import sqlite3
from pathlib import Path

from ..storage.schema import init_db
from ..storage.store import Store
from ..engine.indexer import Indexer
from ..engine.parser import parse_documents
from ..engine.segmenter import segment_text
from ..primitives.normalizer.normalizer import Normalizer
from ..core.config import get_data_dir
from .catalog import Catalog, CatalogShard, CatalogFile
from .shard_planner import ShardPlanner, FileInfo
from ..core.utils import sha256_file


class KnowledgeBaseManager:
    """知识库管理器：分片级增量更新。

    知识库目录结构：
        kb_dir/
        ├── catalog.json
        └── shards/
            ├── shard_0001.db
            ├── shard_0002.db
            └── ...
    """

    def __init__(
        self,
        kb_dir: Path,
        data_dir: Path | None = None,
        kb_id: str = "",
        space_version: str = "v1.0",
        text_norm_version: str = "tn-v1.0",
        shard_threshold: int = 50000,
    ):
        self.kb_dir = Path(kb_dir)
        self.data_dir = data_dir or get_data_dir()
        self.kb_id = kb_id
        self.space_version = space_version
        self.text_norm_version = text_norm_version
        self.planner = ShardPlanner(threshold=shard_threshold)
        self.normalizer = Normalizer(skip_punctuation=True)

        self.kb_dir.mkdir(parents=True, exist_ok=True)
        (self.kb_dir / "shards").mkdir(exist_ok=True)

    @property
    def catalog_path(self) -> Path:
        return self.kb_dir / "catalog.json"

    @property
    def shards_dir(self) -> Path:
        return self.kb_dir / "shards"

    def load_catalog(self) -> Catalog | None:
        if self.catalog_path.exists():
            return Catalog.load(self.catalog_path)
        return None

    def save_catalog(self, catalog: Catalog) -> None:
        catalog.save(self.catalog_path)

    def list_shards(self) -> list[Path]:
        return sorted(self.shards_dir.glob("shard_*.db"))

    def get_file_status(self) -> list[dict]:
        """查询所有文件的状态。"""
        catalog = self.load_catalog()
        if catalog is None:
            return []
        return [
            {
                "source_file": f.source_file,
                "file_hash": f.file_hash,
                "entry_count": f.entry_count,
                "shard_ids": f.shard_ids,
                "indexed_at": f.indexed_at,
            }
            for f in catalog.files
        ]

    def _build_shard_db(
        self,
        shard_id: str,
        source_file: str,
        texts: list[str],
        file_hash: str,
        file_size: int,
    ) -> Path:
        """构建单个分片 DB。"""
        db_path = self.shards_dir / f"{shard_id}.db"
        conn = init_db(db_path)
        store = Store(conn)

        char_id_map_path = self.data_dir / "char_id_map.csv"
        char_id_map = Indexer.load_char_id_map(char_id_map_path)
        indexer = Indexer(
            store=store,
            char_id_map=char_id_map,
            space_version=self.space_version,
            text_norm_version=self.text_norm_version,
        )

        file_id = file_hash[:16]
        entry_count = 0
        for i, text in enumerate(texts):
            norm_result = self.normalizer.normalize(text)
            norm_text = norm_result.text
            if not norm_text:
                continue

            entry_id = f"{self.kb_id}_{shard_id}_{i:06d}"
            coord_seq_ref = f"{source_file}:{i}"

            indexer.index_entry(
                entry_id=entry_id,
                kb_id=self.kb_id,
                norm_text=norm_text,
                raw_text=text,
                norm_offset_map=norm_result.offset_map.to_list(),
                coord_seq_ref=coord_seq_ref,
                file_id=file_id,
                shard_id=shard_id,
            )
            entry_count += 1

        store.insert_kb_file(
            file_id=file_id,
            source_file=source_file,
            file_hash=file_hash,
            file_size=file_size,
            entry_count=entry_count,
            entry_range_start=0,
            entry_range_end=entry_count,
            shard_id=shard_id,
        )
        conn.commit()
        conn.close()
        return db_path

    def add_files(self, files: list[Path]) -> list[str]:
        """添加新文件：创建新分片，更新 catalog。

        Returns:
            新创建的 shard_id 列表。
        """
        catalog = self.load_catalog()
        if catalog is None:
            catalog = Catalog(
                kb_id=self.kb_id,
                name=self.kb_id,
                version="1.0.0",
                space_version=self.space_version,
                text_norm_version=self.text_norm_version,
                created_at=Catalog.now_iso(),
            )

        existing_hashes = {f.file_hash for f in catalog.files}
        existing_names = {f.source_file for f in catalog.files}

        new_shard_ids: list[str] = []
        start_seq = len(catalog.shards)

        for fp in files:
            fp = Path(fp)
            file_hash = sha256_file(fp)
            if file_hash in existing_hashes and fp.name in existing_names:
                continue

            with open(fp, "r", encoding="utf-8") as f:
                texts = [line.strip() for line in f if line.strip()]

            file_info = FileInfo(
                source_file=fp.name,
                file_hash=file_hash,
                file_size_bytes=fp.stat().st_size,
                entry_count=len(texts),
            )

            plans = self.planner.plan([file_info], start_seq=start_seq)
            file_shard_ids: list[str] = []

            for plan in plans:
                db_path = self._build_shard_db(
                    shard_id=plan.shard_id,
                    source_file=plan.source_file,
                    texts=texts[plan.entry_range_start:plan.entry_range_end],
                    file_hash=plan.file_hash,
                    file_size=plan.file_size_bytes,
                )

                db_hash = sha256_file(db_path)
                db_size = db_path.stat().st_size

                catalog.shards.append(CatalogShard(
                    shard_id=plan.shard_id,
                    filename=f"shards/{plan.shard_id}.db",
                    db_sha256=db_hash,
                    db_size_bytes=db_size,
                    entry_count=plan.entry_count,
                    source_files=[plan.source_file],
                    created_at=Catalog.now_iso(),
                ))
                file_shard_ids.append(plan.shard_id)
                new_shard_ids.append(plan.shard_id)
                start_seq += 1

            catalog.files.append(CatalogFile(
                file_id=file_hash[:16],
                source_file=fp.name,
                file_hash=file_hash,
                file_size_bytes=fp.stat().st_size,
                entry_count=len(texts),
                shard_ids=file_shard_ids,
                indexed_at=Catalog.now_iso(),
            ))

        catalog.shard_count = len(catalog.shards)
        catalog.total_entry_count = sum(s.entry_count for s in catalog.shards)
        self.save_catalog(catalog)
        return new_shard_ids

    def update_file(self, file_path: Path) -> list[str]:
        """更新文件：重建该文件对应的分片。

        Returns:
            重建的 shard_id 列表。
        """
        fp = Path(file_path)
        catalog = self.load_catalog()
        if catalog is None:
            return []

        old_file = None
        for f in catalog.files:
            if f.source_file == fp.name:
                old_file = f
                break
        if old_file is None:
            return self.add_files([fp])

        for shard_id in old_file.shard_ids:
            db_path = self.shards_dir / f"{shard_id}.db"
            if db_path.exists():
                db_path.unlink()

        catalog.shards = [s for s in catalog.shards if s.shard_id not in old_file.shard_ids]
        catalog.files = [f for f in catalog.files if f.source_file != fp.name]

        self.save_catalog(catalog)
        return self.add_files([fp])

    def remove_file(self, source_file: str) -> list[str]:
        """删除文件：删除对应分片。

        Returns:
            删除的 shard_id 列表。
        """
        catalog = self.load_catalog()
        if catalog is None:
            return []

        target_file = None
        for f in catalog.files:
            if f.source_file == source_file:
                target_file = f
                break
        if target_file is None:
            return []

        removed_ids: list[str] = []
        for shard_id in target_file.shard_ids:
            db_path = self.shards_dir / f"{shard_id}.db"
            if db_path.exists():
                db_path.unlink()
            removed_ids.append(shard_id)

        catalog.shards = [s for s in catalog.shards if s.shard_id not in target_file.shard_ids]
        catalog.files = [f for f in catalog.files if f.source_file != source_file]
        catalog.shard_count = len(catalog.shards)
        catalog.total_entry_count = sum(s.entry_count for s in catalog.shards)
        self.save_catalog(catalog)
        return removed_ids