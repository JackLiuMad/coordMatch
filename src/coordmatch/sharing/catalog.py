"""catalog.json 读写：分片目录 + 文件级元数据 + 知识库元数据。"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class CatalogShard:
    """分片元数据。"""
    shard_id: str
    filename: str               # shards/shard_0001.db
    db_sha256: str
    db_size_bytes: int
    entry_count: int
    source_files: list[str]
    created_at: str


@dataclass
class CatalogFile:
    """文件级元数据。"""
    file_id: str
    source_file: str
    file_hash: str
    file_size_bytes: int
    entry_count: int
    shard_ids: list[str]
    indexed_at: str


@dataclass
class Catalog:
    """CKB 包目录（catalog.json）。"""
    ckb_format_version: str = "2.0"
    kb_id: str = ""
    name: str = ""
    version: str = ""
    description: str = ""
    author: str = ""
    created_at: str = ""

    space_version: str = "v1.0"
    text_norm_version: str = "tn-v1.0"

    total_entry_count: int = 0
    total_chars: int = 0
    shard_count: int = 0

    shards: list[CatalogShard] = field(default_factory=list)
    files: list[CatalogFile] = field(default_factory=list)

    coord_space_fingerprint: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ckb_format_version": self.ckb_format_version,
            "kb_id": self.kb_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "created_at": self.created_at,
            "space_version": self.space_version,
            "text_norm_version": self.text_norm_version,
            "total_entry_count": self.total_entry_count,
            "total_chars": self.total_chars,
            "shard_count": self.shard_count,
            "shards": [
                {
                    "shard_id": s.shard_id,
                    "filename": s.filename,
                    "db_sha256": s.db_sha256,
                    "db_size_bytes": s.db_size_bytes,
                    "entry_count": s.entry_count,
                    "source_files": s.source_files,
                    "created_at": s.created_at,
                }
                for s in self.shards
            ],
            "files": [
                {
                    "file_id": f.file_id,
                    "source_file": f.source_file,
                    "file_hash": f.file_hash,
                    "file_size_bytes": f.file_size_bytes,
                    "entry_count": f.entry_count,
                    "shard_ids": f.shard_ids,
                    "indexed_at": f.indexed_at,
                }
                for f in self.files
            ],
            "coord_space_fingerprint": self.coord_space_fingerprint,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Catalog":
        shards = [
            CatalogShard(
                shard_id=s["shard_id"],
                filename=s["filename"],
                db_sha256=s["db_sha256"],
                db_size_bytes=s["db_size_bytes"],
                entry_count=s["entry_count"],
                source_files=s.get("source_files", []),
                created_at=s.get("created_at", ""),
            )
            for s in d.get("shards", [])
        ]
        files = [
            CatalogFile(
                file_id=f["file_id"],
                source_file=f["source_file"],
                file_hash=f["file_hash"],
                file_size_bytes=f["file_size_bytes"],
                entry_count=f["entry_count"],
                shard_ids=f.get("shard_ids", []),
                indexed_at=f.get("indexed_at", ""),
            )
            for f in d.get("files", [])
        ]
        return cls(
            ckb_format_version=d.get("ckb_format_version", "2.0"),
            kb_id=d.get("kb_id", ""),
            name=d.get("name", ""),
            version=d.get("version", ""),
            description=d.get("description", ""),
            author=d.get("author", ""),
            created_at=d.get("created_at", ""),
            space_version=d.get("space_version", "v1.0"),
            text_norm_version=d.get("text_norm_version", "tn-v1.0"),
            total_entry_count=d.get("total_entry_count", 0),
            total_chars=d.get("total_chars", 0),
            shard_count=d.get("shard_count", 0),
            shards=shards,
            files=files,
            coord_space_fingerprint=d.get("coord_space_fingerprint", {}),
            tags=d.get("tags", []),
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "Catalog":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")