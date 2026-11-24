"""Parquet 存储实现（M6 生产选项）。

实现 CoordinateStoreInterface + SeqStoreInterface。
使用 pyarrow 读写 Parquet 文件，适合大规模坐标数据。

用法:
    from coordmatch.storage.parquet_store import ParquetCoordinateStore

    store = ParquetCoordinateStore("data/char_coordinate.parquet",
                                   "data/char_id_map.parquet")
    coord = store.get_coordinate("甲")
    char_id = store.get_id("甲")
"""

from __future__ import annotations
from pathlib import Path
from typing import Any

import numpy as np

from .interfaces import CoordinateStoreInterface, SeqStoreInterface


class ParquetCoordinateStore(CoordinateStoreInterface):
    """字级坐标/特征/ID 映射 Parquet 实现（生产选项）。

    启动时加载 Parquet 文件到内存，支持快速单字查询。
    """

    def __init__(self, coord_path: str | Path, id_map_path: str | Path):
        import pyarrow.parquet as pq

        self._coord_cache: dict[str, np.ndarray] = {}
        self._id_cache: dict[str, str] = {}

        table = pq.read_table(coord_path)
        for row in table.to_pylist():
            coords = [float(x) for x in row["coord_full"].split(";")]
            self._coord_cache[row["char"]] = np.array(coords, dtype=np.float32)

        table = pq.read_table(id_map_path)
        for row in table.to_pylist():
            self._id_cache[row["char"]] = row["coord_id"]

    def get_coordinate(self, char: str) -> Any:
        return self._coord_cache.get(char)

    def get_id(self, char: str) -> str:
        return self._id_cache.get(char, "")


class ParquetSeqStore(SeqStoreInterface):
    """条目坐标序列 Parquet 实现（生产选项）。

    序列存储在 Parquet 文件中，按 entry_id 索引。
    写入时追加到文件（或内存缓冲后批量刷盘）。
    """

    def __init__(self, seq_path: str | Path):
        import pyarrow.parquet as pq

        self._seq_path = Path(seq_path)
        self._cache: dict[str, list[str]] = {}

        if self._seq_path.exists():
            table = pq.read_table(self._seq_path)
            for row in table.to_pylist():
                import json
                self._cache[row["entry_id"]] = json.loads(row["id_sequence"])

    def get(self, entry_id: str) -> list[str]:
        return self._cache.get(entry_id, [])

    def write(self, entry_id: str, seq: list[str]) -> None:
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._cache[entry_id] = seq

        table = pa.table({
            "entry_id": pa.array([k for k in self._cache.keys()]),
            "id_sequence": pa.array([json.dumps(v) for v in self._cache.values()]),
        })
        pq.write_table(table, self._seq_path)