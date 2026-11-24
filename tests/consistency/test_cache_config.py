"""cache_config 缓存分层配置策略测试。

覆盖三层策略：自动探测、推荐公式、用户覆盖。
"""

from __future__ import annotations
import sqlite3
from pathlib import Path

import pytest

from coordmatch.storage.cache_config import (
    CacheConfig,
    auto_detect,
    recommend_formula,
    user_override,
    resolve_cache_config,
    detect_and_apply,
)


# ── 自动探测 ──────────────────────────────────────────────────

class TestAutoDetect:
    def test_small_scale(self):
        entries = ["测试"] * 100
        cfg = auto_detect(entries)
        assert cfg.cache_size == -32 * 1024

    def test_medium_scale(self):
        entries = ["测试"] * 50_000
        cfg = auto_detect(entries)
        assert cfg.cache_size == -64 * 1024

    def test_large_scale(self):
        entries = ["测试"] * 200_000
        cfg = auto_detect(entries)
        assert cfg.cache_size == -128 * 1024

    def test_mmap_grows_with_size(self):
        small = auto_detect(["a"] * 100)
        large = auto_detect(["a" * 1000] * 100_000)
        assert large.mmap_size >= small.mmap_size

    def test_page_size_large_data(self):
        entries = ["x" * 10000] * 100_000
        cfg = auto_detect(entries)
        assert cfg.page_size == 8192

    def test_wal_default_on(self):
        cfg = auto_detect(["测试"])
        assert cfg.wal_mode is True


# ── 推荐公式 ──────────────────────────────────────────────────

class TestRecommendFormula:
    def test_basic(self):
        cfg = recommend_formula(entry_count=10000, avg_text_len=20)
        assert cfg.cache_size < 0
        assert cfg.mmap_size > 0

    def test_scales_with_entries(self):
        small = recommend_formula(1000, 20)
        large = recommend_formula(100_000, 20)
        assert abs(large.cache_size) > abs(small.cache_size)

    def test_scales_with_text_len(self):
        short = recommend_formula(10000, 10)
        long_ = recommend_formula(10000, 200)
        assert abs(long_.cache_size) > abs(short.cache_size)

    def test_cache_min_floor(self):
        cfg = recommend_formula(1, 1)
        assert abs(cfg.cache_size) >= 8192

    def test_cache_max_cap(self):
        cfg = recommend_formula(10_000_000, 1000)
        assert abs(cfg.cache_size) <= 512 * 1024

    def test_page_size_large(self):
        cfg = recommend_formula(1_000_000, 500)
        assert cfg.page_size == 8192


# ── 用户覆盖 ──────────────────────────────────────────────────

class TestUserOverride:
    def test_override_cache_size(self):
        base = CacheConfig(cache_size=-32768)
        cfg = user_override(base, cache_size=-131072)
        assert cfg.cache_size == -131072

    def test_override_partial(self):
        base = CacheConfig(cache_size=-32768, mmap_size=268435456)
        cfg = user_override(base, cache_size=-131072)
        assert cfg.cache_size == -131072
        assert cfg.mmap_size == 268435456

    def test_override_ignores_invalid_keys(self):
        base = CacheConfig()
        cfg = user_override(base, invalid_key=999)
        assert cfg == base

    def test_override_none_value(self):
        base = CacheConfig(cache_size=-32768)
        cfg = user_override(base, cache_size=None)
        assert cfg.cache_size == -32768

    def test_override_wal_mode(self):
        base = CacheConfig(wal_mode=True)
        cfg = user_override(base, wal_mode=False)
        assert cfg.wal_mode is False


# ── 三层整合 ──────────────────────────────────────────────────

class TestResolveCacheConfig:
    def test_auto_detect_only(self):
        cfg = resolve_cache_config(entries=["测试"] * 100)
        assert cfg.cache_size == -32 * 1024

    def test_formula_overrides_auto(self):
        cfg = resolve_cache_config(
            entries=["测试"] * 100,
            entry_count=200_000,
            avg_text_len=50,
        )
        assert cfg.cache_size == -128 * 1024 or abs(cfg.cache_size) > 32768

    def test_user_overrides_all(self):
        cfg = resolve_cache_config(
            entries=["测试"] * 100,
            entry_count=200_000,
            avg_text_len=50,
            user_config={"cache_size": -999999},
        )
        assert cfg.cache_size == -999999

    def test_no_args_returns_default(self):
        cfg = resolve_cache_config()
        assert isinstance(cfg, CacheConfig)

    def test_empty_entries(self):
        cfg = resolve_cache_config(entries=[])
        assert isinstance(cfg, CacheConfig)


# ── apply 到连接 ─────────────────────────────────────────────

class TestApplyToConnection:
    def test_apply_no_error(self, tmp_path):
        conn = sqlite3.connect(str(tmp_path / "test.db"))
        cfg = CacheConfig(cache_size=-65536, mmap_size=268435456)
        cfg.apply(conn)
        result = conn.execute("PRAGMA cache_size").fetchone()
        assert result[0] == -65536
        conn.close()

    def test_detect_and_apply(self, tmp_path):
        conn = sqlite3.connect(str(tmp_path / "test.db"))
        cfg = detect_and_apply(conn, entries=["测试"] * 100)
        assert cfg.cache_size == -32 * 1024
        result = conn.execute("PRAGMA cache_size").fetchone()
        assert result[0] == -32 * 1024
        conn.close()

    def test_detect_and_apply_with_user_override(self, tmp_path):
        conn = sqlite3.connect(str(tmp_path / "test.db"))
        cfg = detect_and_apply(
            conn,
            entries=["测试"] * 100,
            user_config={"cache_size": -200000},
        )
        assert cfg.cache_size == -200000
        conn.close()


# ── to_dict ──────────────────────────────────────────────────

class TestToDict:
    def test_to_dict_roundtrip(self):
        cfg = CacheConfig(cache_size=-99999, mmap_size=123, page_size=8192, wal_mode=False)
        d = cfg.to_dict()
        assert d == {
            "cache_size": -99999,
            "mmap_size": 123,
            "page_size": 8192,
            "wal_mode": False,
        }