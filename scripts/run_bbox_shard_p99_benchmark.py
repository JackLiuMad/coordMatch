"""单机 vs 多分片 P99 延迟基准测试。

验证 P0-3 修复（ShardEngine 支持 bbox 召回）后，
多分片模式的 bbox 召回性能是否与单机模式一致。

测试方案：
- 单机模式：MatchEngine + bbox_recall，查询 bench_10000.db
- 多分片模式：MultiShardEngine + bbox_recall，查询 4 个分片 DB
- 50 个固定查询（FIXED_IDXS），计算 P50/P99 延迟
"""
from __future__ import annotations
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "coordmatch-data" / "src"))

from coordmatch.storage.schema import init_db
from coordmatch.service.api.match import MatchEngine
from coordmatch.sharding.multi_shard_engine import MultiShardEngine

DATA_DIR = ROOT / "coordmatch-data" / "src" / "coordmatch_data" / "data"
BENCH_DIR = ROOT / "data" / "benchmark_scale"
SHARDS_DIR = BENCH_DIR / "shards"

FIXED_IDXS = list(range(0, 10000, 200))


def load_entries(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_queries(entries: list[str]) -> list[str]:
    queries = []
    for idx in FIXED_IDXS:
        text = entries[idx]
        if "]" in text:
            text = text.split("]", 1)[1].strip()
        queries.append(text[:15])
    return queries


def measure_single_engine(queries: list[str], db_path: Path) -> dict:
    """单机模式：MatchEngine + bbox。"""
    conn = init_db(db_path)
    engine = MatchEngine(
        data_dir=DATA_DIR,
        db_conn=conn,
        recall_mode="bbox",
        bbox_margin=0.005,
        bbox_dim_selection="dynamic",
        bbox_n_dims=3,
        bbox_min_hit_ratio=0.5,
    )

    latencies = []
    for q in queries:
        t0 = time.perf_counter()
        engine.match(q, top_k=10, scenario="text")
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

    conn.close()

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p99 = latencies[int(len(latencies) * 0.99)]
    mean = sum(latencies) / len(latencies)

    return {
        "mode": "single (MatchEngine + bbox)",
        "p50_ms": round(p50, 2),
        "p99_ms": round(p99, 2),
        "mean_ms": round(mean, 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "n_queries": len(queries),
    }


def measure_multi_shard_engine(queries: list[str]) -> dict:
    """多分片模式：MultiShardEngine + bbox。"""
    engine = MultiShardEngine(
        data_dir=DATA_DIR,
        max_workers=4,
        recall_mode="bbox",
        bbox_margin=0.005,
        bbox_dim_selection="dynamic",
        bbox_n_dims=3,
        bbox_min_hit_ratio=0.5,
    )

    shard_files = sorted(SHARDS_DIR.glob("shard_*.db"))
    for i, db_path in enumerate(shard_files):
        engine.add_shard(db_path, f"shard_{i:04d}", f"kb-shard-{i:04d}")

    latencies = []
    for q in queries:
        t0 = time.perf_counter()
        engine.match(q, top_k=10)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

    engine.close()

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p99 = latencies[int(len(latencies) * 0.99)]
    mean = sum(latencies) / len(latencies)

    return {
        "mode": "multi-shard (MultiShardEngine + bbox)",
        "p50_ms": round(p50, 2),
        "p99_ms": round(p99, 2),
        "mean_ms": round(mean, 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "n_queries": len(queries),
        "n_shards": len(shard_files),
    }


def main():
    print("=" * 70)
    print("单机 vs 多分片 P99 延迟基准测试")
    print("验证 P0-3 修复：ShardEngine 支持 bbox 召回")
    print("=" * 70)

    entries = load_entries(BENCH_DIR / "entries_10000.json")
    queries = build_queries(entries)
    print(f"\n查询数: {len(queries)} (FIXED_IDXS)")
    print(f"数据目录: {DATA_DIR}")
    print(f"单机DB: {BENCH_DIR / 'bench_10000.db'}")
    print(f"分片DB: {SHARDS_DIR} ({len(list(SHARDS_DIR.glob('shard_*.db')))} 个分片)")

    print("\n--- 单机模式测试 ---")
    single_result = measure_single_engine(queries, BENCH_DIR / "bench_10000.db")
    print(f"  P50: {single_result['p50_ms']:.2f}ms")
    print(f"  P99: {single_result['p99_ms']:.2f}ms")
    print(f"  Mean: {single_result['mean_ms']:.2f}ms")
    print(f"  Min/Max: {single_result['min_ms']:.2f}/{single_result['max_ms']:.2f}ms")

    print("\n--- 多分片模式测试 ---")
    multi_result = measure_multi_shard_engine(queries)
    print(f"  P50: {multi_result['p50_ms']:.2f}ms")
    print(f"  P99: {multi_result['p99_ms']:.2f}ms")
    print(f"  Mean: {multi_result['mean_ms']:.2f}ms")
    print(f"  Min/Max: {multi_result['min_ms']:.2f}/{multi_result['max_ms']:.2f}ms")
    print(f"  分片数: {multi_result['n_shards']}")

    print("\n" + "=" * 70)
    print("对比总结")
    print("=" * 70)
    print(f"{'指标':<15} {'单机模式':<20} {'多分片模式':<20} {'差异':<15}")
    print(f"{'P50 (ms)':<15} {single_result['p50_ms']:<20} {multi_result['p50_ms']:<20} {multi_result['p50_ms'] - single_result['p50_ms']:+.2f}ms")
    print(f"{'P99 (ms)':<15} {single_result['p99_ms']:<20} {multi_result['p99_ms']:<20} {multi_result['p99_ms'] - single_result['p99_ms']:+.2f}ms")
    print(f"{'Mean (ms)':<15} {single_result['mean_ms']:<20} {multi_result['mean_ms']:<20} {multi_result['mean_ms'] - single_result['mean_ms']:+.2f}ms")

    p99_ratio = multi_result['p99_ms'] / single_result['p99_ms'] if single_result['p99_ms'] > 0 else 0
    print(f"\nP99 比值 (多分片/单机): {p99_ratio:.2f}x")
    if p99_ratio < 3.0:
        print("✅ 多分片 P99 延迟在单机的 3x 以内，bbox 召回已正确集成到分片引擎")
    else:
        print("⚠ 多分片 P99 延迟偏高，需进一步检查 bbox 是否在分片模式中正确生效")


if __name__ == "__main__":
    main()