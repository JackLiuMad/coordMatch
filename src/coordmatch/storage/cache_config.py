"""L1.storage.cache_config: SQLite 缓存分层配置策略。

三层策略（优先级从低到高）：
  1. 自动探测：探测用户内容特征（条目数、平均长度），初步分配
  2. 推荐公式：基于知识库大小和内容大小的经验公式
  3. 用户覆盖：用户显式指定参数，最高优先级

最终配置 = 用户覆盖 > 推荐公式 > 自动探测
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path

import sqlite3


@dataclass(frozen=True)
class CacheConfig:
    """SQLite 缓存配置。

    Attributes:
        cache_size: PRAGMA cache_size，负数=KB，正数=页数。
                    推荐 -N（N KB），SQLite 用 N KB 内存做页缓存。
        mmap_size: PRAGMA mmap_size，内存映射 I/O 字节数。0=禁用。
        page_size: PRAGMA page_size，数据库页大小字节。
        wal_mode: 是否启用 WAL 模式（并发读优）。
    """
    cache_size: int = -65536
    mmap_size: int = 268435456
    page_size: int = 4096
    wal_mode: bool = True

    def apply(self, conn: sqlite3.Connection) -> None:
        """将配置应用到 SQLite 连接。"""
        conn.execute(f"PRAGMA page_size = {self.page_size}")
        if self.wal_mode:
            conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(f"PRAGMA cache_size = {self.cache_size}")
        conn.execute(f"PRAGMA mmap_size = {self.mmap_size}")

    def to_dict(self) -> dict:
        return {
            "cache_size": self.cache_size,
            "mmap_size": self.mmap_size,
            "page_size": self.page_size,
            "wal_mode": self.wal_mode,
        }


def _estimate_text_size(entries: list[str]) -> tuple[int, int]:
    """估算条目文本大小，返回 (条目数, 总字节数)。"""
    count = len(entries)
    total_bytes = sum(len(e.encode("utf-8")) for e in entries)
    return count, total_bytes


def auto_detect(entries: list[str]) -> CacheConfig:
    """第一步：自动探测内容特征，初步分配缓存。

    策略：
      - 小规模（<1万条目）: 32MB cache
      - 中规模（1-10万）: 64MB cache
      - 大规模（>10万）: 128MB cache
      - mmap_size = max(256MB, 总文本大小 × 2)
    """
    count, total_bytes = _estimate_text_size(entries)

    if count < 10_000:
        cache_kb = 32 * 1024
    elif count < 100_000:
        cache_kb = 64 * 1024
    else:
        cache_kb = 128 * 1024

    mmap = max(268_435_456, total_bytes * 2)

    page = 4096
    if total_bytes > 500 * 1024 * 1024:
        page = 8192

    return CacheConfig(
        cache_size=-cache_kb,
        mmap_size=mmap,
        page_size=page,
        wal_mode=True,
    )


def recommend_formula(
    entry_count: int,
    avg_text_len: int,
) -> CacheConfig:
    """第二步：推荐公式，基于知识库大小和内容大小。

    公式：
      cache_size_kb = 16384 + entry_count × 0.5 + total_text_kb × 0.3
      mmap_size    = max(256MB, total_text × 4)
      page_size    = 4096 if total < 500MB else 8192

    其中 total_text = entry_count × avg_text_len（UTF-8 估算 ×3 for 中文）。

    Args:
        entry_count: 条目总数
        avg_text_len: 平均文本字符数
    """
    total_chars = entry_count * avg_text_len
    total_bytes_est = total_chars * 3
    total_kb = total_bytes_est // 1024

    cache_kb = int(16384 + entry_count * 0.5 + total_kb * 0.3)
    cache_kb = max(cache_kb, 8192)
    cache_kb = min(cache_kb, 512 * 1024)

    mmap = max(268_435_456, total_bytes_est * 4)

    page = 4096
    if total_bytes_est > 500 * 1024 * 1024:
        page = 8192

    return CacheConfig(
        cache_size=-cache_kb,
        mmap_size=mmap,
        page_size=page,
        wal_mode=True,
    )


def user_override(
    base: CacheConfig,
    **overrides: int | bool,
) -> CacheConfig:
    """第三步：用户覆盖，最高优先级。

    仅覆盖用户显式指定的参数，其余保持 base 配置。

    Args:
        base: 基础配置（来自自动探测或推荐公式）
        **overrides: 可选 cache_size/mmap_size/page_size/wal_mode
    """
    valid_keys = {"cache_size", "mmap_size", "page_size", "wal_mode"}
    filtered = {k: v for k, v in overrides.items() if k in valid_keys and v is not None}
    return replace(base, **filtered)


def resolve_cache_config(
    entries: list[str] | None = None,
    entry_count: int | None = None,
    avg_text_len: int | None = None,
    user_config: dict | None = None,
) -> CacheConfig:
    """三层策略整合：自动探测 → 推荐公式 → 用户覆盖。

    优先级：用户覆盖 > 推荐公式 > 自动探测

    Args:
        entries: 条目文本列表（用于自动探测）。若提供则先走自动探测。
        entry_count: 条目数（用于推荐公式）。需与 avg_text_len 同时提供。
        avg_text_len: 平均文本长度（用于推荐公式）。
        user_config: 用户显式配置字典，最高优先级。

    Returns:
        最终 CacheConfig。
    """
    if entries is not None and len(entries) > 0:
        config = auto_detect(entries)
    else:
        config = CacheConfig()

    if entry_count is not None and avg_text_len is not None:
        config = recommend_formula(entry_count, avg_text_len)

    if user_config:
        config = user_override(config, **user_config)

    return config


def detect_and_apply(
    conn: sqlite3.Connection,
    entries: list[str] | None = None,
    user_config: dict | None = None,
) -> CacheConfig:
    """便捷方法：探测 + 应用配置到连接。

    Args:
        conn: SQLite 连接
        entries: 条目文本列表（可选）
        user_config: 用户覆盖配置（可选，最高优先级）

    Returns:
        应用的 CacheConfig。
    """
    config = resolve_cache_config(
        entries=entries,
        user_config=user_config,
    )
    config.apply(conn)
    return config