"""L0.utils: 纯 stdlib 工具（无 numpy 依赖）。"""

from __future__ import annotations
import hashlib
import json
from typing import Any


def sha256_hash(data: bytes) -> str:
    """对字节计算 SHA256，返回十六进制字符串。"""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    """对文件计算 SHA256，返回十六进制字符串（流式读取）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_sort(items: list[Any], key: Any = None) -> list[Any]:
    """稳定排序（Python sorted 本身稳定）。"""
    return sorted(items, key=key)


def clamp(x: float, lo: float, hi: float) -> float:
    """将 x 限制在 [lo, hi]。"""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def deep_freeze(obj: Any) -> Any:
    """不可变包装：递归把 dict/list/tuple 转为不可变形式。"""
    if isinstance(obj, dict):
        return tuple((k, deep_freeze(v)) for k, v in obj.items())
    if isinstance(obj, list):
        return tuple(deep_freeze(v) for v in obj)
    return obj


def to_json_bytes(obj: Any) -> bytes:
    """确定性 JSON 序列化（sort_keys，确保哈希稳定）。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")