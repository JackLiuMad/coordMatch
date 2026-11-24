"""L0.errors: 异常体系。

所有异常继承 CoordMatchError（基类，含 code + message + context）。
错误码规范：{LAYER}.{MODULE}.{REASON}，如 "L3.matcher.timeout"。
"""

from __future__ import annotations
from typing import Any


class CoordMatchError(Exception):
    """基类。"""

    def __init__(self, code: str, message: str, context: dict[str, Any] | None = None):
        self.code = code
        self.message = message
        self.context = context or {}
        super().__init__(f"[{code}] {message}")


class ConfigError(CoordMatchError):
    """配置错误（manifest 缺失、版本不匹配）。"""


class DataError(CoordMatchError):
    """数据错误（条目格式、ID 冲突）。"""


class EntryValidationError(DataError):
    """条目校验失败（字段缺失、类型错）。"""


class IdCollisionError(DataError):
    """ID 哈希冲突。"""


class StorageError(CoordMatchError):
    """存储错误（PG 连接、Parquet 读取）。"""


class StorageTimeoutError(StorageError):
    """存储超时。"""


class ComputationError(CoordMatchError):
    """计算错误（球面码、编码、距离）。"""


class SphereCodeError(ComputationError):
    """球面码生成失败。"""


class EncodingError(ComputationError):
    """特征编码失败。"""


class MatchTimeoutError(CoordMatchError):
    """匹配超时（Engine timeout_ms 到期）。"""


class PermissionError(CoordMatchError):
    """权限拒绝。"""