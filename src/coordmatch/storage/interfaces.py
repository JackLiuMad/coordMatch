"""L2 storage 接口定义（M5 抽象化改造）。

框架 v1.2 §3.3 + G1 修正：接口 + 参考实现模式。
所有 L2 参考实现统一带 Reference 后缀，继承对应接口。

接口清单（5 个）：
  - EntryStoreInterface: 知识库条目元数据 + id_sequence
  - InvertedIndexInterface: 分段倒排
  - BloomIndexInterface: ngram 签名 + 条目字符集
  - SeqStoreInterface: 条目坐标序列（M6 独立实现）
  - CoordinateStoreInterface: 字级坐标/特征/ID 映射（M6 独立实现）

不进接口的 L2 模块：
  - ManifestStore: 内部一致性校验，G5 修正明确不进扩展点
  - schema.py: SQLite 建表脚本，默认实现内部细节
  - cache_config.py: SQLite 缓存配置，默认实现内部细节
  - startup_check.py: 归入 ManifestStore 内部
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any


class EntryStoreInterface(ABC):
    """知识库条目存储接口（L2 扩展点）。

    用户可替换场景：PG/SQLite/DuckDB 多种实现。

    契约:
        insert_kb_entry 写入条目，get_kb_entry 读取条目。
        所有写操作需在事务内，调用方负责 commit。
    """

    @abstractmethod
    def insert_kb_entry(
        self,
        entry_id: str,
        kb_id: str,
        content_text: str,
        content_raw: str,
        content_hash: str,
        norm_offset_map: list[dict],
        coord_seq_ref: str,
        id_sequence: list[str],
        space_version: str,
        text_norm_version: str,
        permissions: dict | None = None,
        quality_flag: str = "normal",
    ) -> None:
        """插入或替换知识库条目。"""
        ...

    @abstractmethod
    def get_kb_entry(self, entry_id: str) -> dict | None:
        """查询单个条目，返回字段字典或 None。"""
        ...


class InvertedIndexInterface(ABC):
    """分段倒排索引接口（L2 扩展点）。

    用户可替换场景：PG/SQLite 多种实现。

    契约:
        insert_seg_inverted 写入倒排记录。
        查询逻辑在 engine/ 层通过 db_conn 直接执行 SQL（M6 可提升到接口）。
    """

    @abstractmethod
    def insert_seg_inverted(
        self, seg_name: str, seg_code: str, entry_id: str, position: int,
    ) -> None:
        """插入分段倒排记录。"""
        ...


class BloomIndexInterface(ABC):
    """布隆索引接口（L2 扩展点）。

    用户可替换场景：内存/Redis 多种实现。

    契约:
        insert_ngram_signature 写入 ngram 布隆签名。
        insert_entry_char_set 写入条目字符集。
    """

    @abstractmethod
    def insert_ngram_signature(
        self, entry_id: str, n: int, sig_bitmap: bytes,
    ) -> None:
        """插入 ngram 布隆签名。"""
        ...

    @abstractmethod
    def insert_entry_char_set(self, entry_id: str, char: str) -> None:
        """插入条目字符集记录。"""
        ...


class SeqStoreInterface(ABC):
    """条目坐标序列存储接口（L2 扩展点，M6 独立实现）。

    用户可替换场景：Parquet/SQLite 分片存储。

    当前实现：id_sequence 嵌入 kb_entry 表（JSON 字段），
    通过 EntryStore.insert_kb_entry/get_kb_entry 访问。
    M6 公开化时拆分为独立存储。
    """

    @abstractmethod
    def get(self, entry_id: str) -> list[str]:
        """获取条目的 ID 序列。"""
        ...

    @abstractmethod
    def write(self, entry_id: str, seq: list[str]) -> None:
        """写入条目的 ID 序列。"""
        ...


class CoordinateStoreInterface(ABC):
    """字级坐标/特征/ID 映射存储接口（L2 扩展点，M6 独立实现）。

    用户可替换场景：Parquet/SQLite/S3 多种实现。

    当前实现：坐标数据以 CSV 文件存在（char_coordinate.csv,
    char_features.csv, char_id_map.csv），在 service/api/match.py 中加载。
    M6 公开化时包装为独立存储实现。
    """

    @abstractmethod
    def get_coordinate(self, char: str) -> Any:
        """获取单字坐标。"""
        ...

    @abstractmethod
    def get_id(self, char: str) -> str:
        """获取单字 ID。"""
        ...