"""维度数量对比测试（修正版）：Top-3 vs Top-4 vs Top-5 动态选维。

关键修正：
  - 使用固定idxs，确保不同DB规模下测试同一组查询条目（可比较）
  - 之前random.sample(range(n), k)在不同n下选出完全不同的idxs，导致结果不可比
  - 样本量50条（平衡统计可靠性和运行时间）
  - 优先使用dims=4/5加速（已证明比dims=3快3倍）
"""
from __future__ import annotations
import json, random, sqlite3, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "coordmatch-data" / "src"))

from opencc import OpenCC
from coordmatch.service.api.match import MatchEngine
from coordmatch.engine.permission import UserContext

DATA_DIR = ROOT / "coordmatch-data" / "src" / "coordmatch_data" / "data"
BENCH_DIR = ROOT / "data" / "benchmark_scale"

CC = OpenCC("s2t")

# 固定的50个idxs，均匀分布在0-9999范围内，确保所有DB规模(10K-50K)都能使用
FIXED_IDXS = list(range(0, 10000, 200))  # [0, 200, 400, ..., 9800] 共50个

random.seed(42)
np.random.seed(42)


def strip_entry_id(text):
    if "]" in text:
        return text.split("]", 1)[1].strip()
    return text


def run_scenario1(entries, idxs, engine):
    hits = 0
    user = UserContext(user_id="bench", level="public")
    for idx in idxs:
        q = strip_entry_id(entries[idx])
        eid = f"entry_{idx:05d}"
        r = engine.match(q, user=user, top_k=10, top_n=50, scenario="text")
        if eid in [x.entry_id for x in r.results]:
            hits += 1
    return hits / len(idxs) * 100


def run_scenario2(entries, idxs, engine):
    hits = 0
    user = UserContext(user_id="bench", level="public")
    for idx in idxs:
        q = CC.convert(strip_entry_id(entries[idx]))
        eid = f"entry_{idx:05d}"
        r = engine.match(q, user=user, top_k=10, top_n=50, scenario="text")
        if eid in [x.entry_id for x in r.results]:
            hits += 1
    return hits / len(idxs) * 100


def main():
    print("=" * 80, flush=True)
    print("维度数量对比测试（修正版）：固定idxs + Top-3/4/5", flush=True)
    print(f"固定idxs: {FIXED_IDXS[:5]}...{FIXED_IDXS[-5:]} (共{len(FIXED_IDXS)}个)", flush=True)
    print("=" * 80, flush=True)

    DB_SIZES = [10000, 20000, 30000, 40000, 50000]
    DIMS_LIST = [3, 4, 5]

    results = {}

    for db_size in DB_SIZES:
        entries_path = BENCH_DIR / f"entries_{db_size}.json"
        db_path = BENCH_DIR / f"bench_{db_size}.db"

        if not entries_path.exists() or not db_path.exists():
            print(f"\n[跳过] {db_size} 数据不存在", flush=True)
            continue

        with open(entries_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-65536")

        idxs = [i for i in FIXED_IDXS if i < len(entries)]

        for n_dims in DIMS_LIST:
            key = f"db{db_size}_dims{n_dims}"
            print(f"\n[DB={db_size} dims={n_dims} n={len(idxs)}]", flush=True)

            engine = MatchEngine(
                data_dir=DATA_DIR, db_conn=conn,
                space_version="v1.0", text_norm_version="tn-v1.0",
                kb_id="kb-bench", recall_mode="bbox",
                bbox_n_dims=n_dims,
            )

            t0 = time.time()
            s1 = run_scenario1(entries, idxs, engine)
            t1 = time.time()
            print(f"  场景1 精确匹配: {s1:.1f}% ({t1-t0:.1f}s)", flush=True)

            t0 = time.time()
            s2 = run_scenario2(entries, idxs, engine)
            t1 = time.time()
            print(f"  场景2 繁简变体: {s2:.1f}% ({t1-t0:.1f}s)", flush=True)

            results[key] = {
                "db_size": db_size, "n_dims": n_dims, "n_queries": len(idxs),
                "scenario1": s1, "scenario2": s2,
            }

        conn.close()

    out_path = BENCH_DIR / "dims_comparison_fixed_idxs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("维度数量对比汇总（固定idxs）", flush=True)
    print("=" * 80, flush=True)

    print("\n--- 场景1：精确匹配 Top-10命中率 ---", flush=True)
    print(f"\n{'DB大小':<10} {'n_dims=3':<14} {'n_dims=4':<14} {'n_dims=5':<14}", flush=True)
    print("-" * 52, flush=True)
    for ds in DB_SIZES:
        row = []
        for nd in DIMS_LIST:
            key = f"db{ds}_dims{nd}"
            if key in results:
                row.append(f"{results[key]['scenario1']:.1f}%")
            else:
                row.append("N/A")
        print(f"{ds:<10} {row[0]:<14} {row[1]:<14} {row[2]:<14}", flush=True)

    print("\n--- 场景2：繁简变体 Top-10命中率 ---", flush=True)
    print(f"\n{'DB大小':<10} {'n_dims=3':<14} {'n_dims=4':<14} {'n_dims=5':<14}", flush=True)
    print("-" * 52, flush=True)
    for ds in DB_SIZES:
        row = []
        for nd in DIMS_LIST:
            key = f"db{ds}_dims{nd}"
            if key in results:
                row.append(f"{results[key]['scenario2']:.1f}%")
            else:
                row.append("N/A")
        print(f"{ds:<10} {row[0]:<14} {row[1]:<14} {row[2]:<14}", flush=True)

    print("\n--- 查询耗时（秒）---", flush=True)
    print(f"\n{'DB大小':<10} {'n_dims=3':<14} {'n_dims=4':<14} {'n_dims=5':<14}", flush=True)
    print("-" * 52, flush=True)
    for ds in DB_SIZES:
        row = []
        for nd in DIMS_LIST:
            key = f"db{ds}_dims{nd}"
            if key in results:
                row.append(f"{results[key].get('time_s1', 0):.1f}s")
            else:
                row.append("N/A")
        print(f"{ds:<10} {row[0]:<14} {row[1]:<14} {row[2]:<14}", flush=True)


if __name__ == "__main__":
    main()