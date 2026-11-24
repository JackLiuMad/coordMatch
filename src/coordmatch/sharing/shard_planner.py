"""分片规划：混合策略（按源文件分片，超阈值自动切片）。"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from ..core.utils import sha256_file


SHARD_ENTRY_THRESHOLD = 50000


@dataclass
class ShardPlan:
    """单个分片的规划。"""
    shard_id: str
    source_file: str
    file_hash: str
    file_size_bytes: int
    entry_range_start: int
    entry_range_end: int
    entry_count: int


@dataclass
class FileInfo:
    """源文件信息。"""
    source_file: str
    file_hash: str
    file_size_bytes: int
    entry_count: int



def plan_shards(
    files: list[FileInfo],
    threshold: int = SHARD_ENTRY_THRESHOLD,
    start_seq: int = 0,
) -> list[ShardPlan]:
    """混合分片规划。

    规则：
    - 单文件条目数 <= threshold → 单分片
    - 单文件条目数 > threshold → 按 threshold 自动切片

    Args:
        files: 源文件信息列表。
        threshold: 单分片最大条目数（默认 50000）。
        start_seq: 分片序号起始值。

    Returns:
        分片规划列表。
    """
    plans: list[ShardPlan] = []
    seq = start_seq

    for file in files:
        if file.entry_count <= threshold:
            plans.append(ShardPlan(
                shard_id=f"shard_{seq:04d}",
                source_file=file.source_file,
                file_hash=file.file_hash,
                file_size_bytes=file.file_size_bytes,
                entry_range_start=0,
                entry_range_end=file.entry_count,
                entry_count=file.entry_count,
            ))
            seq += 1
        else:
            num_sub = -(-file.entry_count // threshold)
            for i in range(num_sub):
                start = i * threshold
                end = min((i + 1) * threshold, file.entry_count)
                plans.append(ShardPlan(
                    shard_id=f"shard_{seq:04d}",
                    source_file=file.source_file,
                    file_hash=file.file_hash,
                    file_size_bytes=file.file_size_bytes,
                    entry_range_start=start,
                    entry_range_end=end,
                    entry_count=end - start,
                ))
                seq += 1

    return plans


class ShardPlanner:
    """分片规划器。"""

    def __init__(self, threshold: int = SHARD_ENTRY_THRESHOLD):
        self.threshold = threshold

    def plan(
        self, files: list[FileInfo], start_seq: int = 0,
    ) -> list[ShardPlan]:
        return plan_shards(files, self.threshold, start_seq)

    @staticmethod
    def collect_file_info(file_paths: list[Path]) -> list[FileInfo]:
        """收集文件信息（文件名 + 哈希 + 大小 + 条目数）。

        条目数按行数计算（每行一个条目），空行跳过。
        """
        infos: list[FileInfo] = []
        for fp in file_paths:
            fp = Path(fp)
            file_hash = sha256_file(fp)
            file_size = fp.stat().st_size
            with open(fp, "r", encoding="utf-8") as f:
                entry_count = sum(1 for line in f if line.strip())
            infos.append(FileInfo(
                source_file=fp.name,
                file_hash=file_hash,
                file_size_bytes=file_size,
                entry_count=entry_count,
            ))
        return infos