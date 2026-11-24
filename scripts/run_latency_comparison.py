"""bbox vs BM25 延迟对比测试。

使用固定idxs确保可比性，同时测量bbox(dims=3/4/5)和BM25的单条查询延迟。
"""
from __future__ import annotations
import json, random, sqlite3, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "coordmatch-data" / "src"))

import jieba
from opencc import OpenCC
from rank_bm25 import BM25Okapi
from coordmatch.service.api.match import MatchEngine
from coordmatch.engine.permission import UserContext

DATA_DIR = ROOT / "coordmatch-data" / "src" / "coordmatch_data" / "data"
BENCH_DIR = ROOT / "data" / "benchmark_scale"

CC = OpenCC("s2t")
FIXED_IDXS = list(range(0, 10000, 200))  # 50个固定idxs


def strip_entry_id(text):
    if "]" in text:
        return text.split("]", 1)[1].strip()
    return text


class BM25Searcher:
    def __init__(self, docs):
        processed = [strip_entry_id(d) for d in docs]
        self.tokenized = [list(jieba.cut(doc)) for doc in processed]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query, top_k=10):
        q = strip_entry_id(query)
        tokens = list(jieba.cut(q))
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [(idx, float(scores[idx])) for idx in ranked[:top_k]]


def main():
    print("=" * 80, flush=True)
    print("bbox vs BM25 延迟对比测试", flush=True)
    print(f"固定idxs: {len(FIXED_IDXS)}个", flush=True)
    print("=" * 80, flush=True)

    DB_SIZES = [10000, 20000, 30000, 40000, 50000]
    user = UserContext(user_id="bench", level="public")

    results = {}

    for db_size in DB_SIZES:
        entries_path = BENCH_DIR / f"entries_{db_size}.json"
        db_path = BENCH_DIR / f"bench_{db_size}.db"

        if not entries_path.exists() or not db_path.exists():
            print(f"\n[跳过] {db_size} 数据不存在", flush=True)
            continue

        with open(entries_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        idxs = [i for i in FIXED_IDXS if i < len(entries)]
        queries_s1 = [strip_entry_id(entries[i]) for i in idxs]
        queries_s2 = [CC.convert(strip_entry_id(entries[i])) for i in idxs]

        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-65536")

        print(f"\n{'='*60}", flush=True)
        print(f"DB={db_size} n={len(idxs)}", flush=True)
        print(f"{'='*60}", flush=True)

        # --- BM25 ---
        print(f"  初始化BM25...", flush=True)
        t0 = time.time()
        bm25 = BM25Searcher(entries)
        t1 = time.time()
        print(f"  BM25初始化: {t1-t0:.1f}s", flush=True)

        # BM25 场景1
        t0 = time.time()
        for q in queries_s1:
            bm25.search(q, top_k=10)
        t1 = time.time()
        bm25_s1_total = t1 - t0
        bm25_s1_per = bm25_s1_total / len(idxs) * 1000
        print(f"  BM25 场景1: {bm25_s1_total:.3f}s total, {bm25_s1_per:.2f}ms/条", flush=True)

        # BM25 场景2
        t0 = time.time()
        for q in queries_s2:
            bm25.search(q, top_k=10)
        t1 = time.time()
        bm25_s2_total = t1 - t0
        bm25_s2_per = bm25_s2_total / len(idxs) * 1000
        print(f"  BM25 场景2: {bm25_s2_total:.3f}s total, {bm25_s2_per:.2f}ms/条", flush=True)

        # --- bbox (dims=3/4/5) ---
        for n_dims in [3, 4, 5]:
            print(f"\n  bbox dims={n_dims}...", flush=True)
            engine = MatchEngine(
                data_dir=DATA_DIR, db_conn=conn,
                space_version="v1.0", text_norm_version="tn-v1.0",
                kb_id="kb-bench", recall_mode="bbox",
                bbox_n_dims=n_dims,
            )

            # bbox 场景1
            t0 = time.time()
            for q in queries_s1:
                engine.match(q, user=user, top_k=10, top_n=50, scenario="text")
            t1 = time.time()
            bbox_s1_total = t1 - t0
            bbox_s1_per = bbox_s1_total / len(idxs) * 1000
            print(f"  bbox dims={n_dims} 场景1: {bbox_s1_total:.3f}s total, {bbox_s1_per:.2f}ms/条", flush=True)

            # bbox 场景2
            t0 = time.time()
            for q in queries_s2:
                engine.match(q, user=user, top_k=10, top_n=50, scenario="text")
            t1 = time.time()
            bbox_s2_total = t1 - t0
            bbox_s2_per = bbox_s2_total / len(idxs) * 1000
            print(f"  bbox dims={n_dims} 场景2: {bbox_s2_total:.3f}s total, {bbox_s2_per:.2f}ms/条", flush=True)

            key = f"db{db_size}_dims{n_dims}"
            results[key] = {
                "db_size": db_size, "n_dims": n_dims, "n_queries": len(idxs),
                "bbox_s1_ms_per": round(bbox_s1_per, 2),
                "bbox_s2_ms_per": round(bbox_s2_per, 2),
                "bbox_s1_total_s": round(bbox_s1_total, 3),
                "bbox_s2_total_s": round(bbox_s2_total, 3),
            }

        # 保存BM25结果
        bm25_key = f"db{db_size}_bm25"
        results[bm25_key] = {
            "db_size": db_size, "n_queries": len(idxs),
            "bm25_s1_ms_per": round(bm25_s1_per, 2),
            "bm25_s2_ms_per": round(bm25_s2_per, 2),
            "bm25_s1_total_s": round(bm25_s1_total, 3),
            "bm25_s2_total_s": round(bm25_s2_total, 3),
            "bm25_init_s": round(t1 - t0, 3) if False else None,
        }

        conn.close()

    out_path = BENCH_DIR / "latency_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}", flush=True)

    # 汇总表
    print("\n" + "=" * 80, flush=True)
    print("延迟对比汇总（ms/条）", flush=True)
    print("=" * 80, flush=True)

    print("\n--- 场景1：精确匹配 单条延迟(ms) ---", flush=True)
    print(f"\n{'DB大小':<10} {'BM25':<12} {'dims=3':<12} {'dims=4':<12} {'dims=5':<12}", flush=True)
    print("-" * 58, flush=True)
    for ds in DB_SIZES:
        bm25_key = f"db{ds}_bm25"
        bm25_val = results.get(bm25_key, {}).get("bm25_s1_ms_per", "N/A")
        row = []
        for nd in [3, 4, 5]:
            key = f"db{ds}_dims{nd}"
            val = results.get(key, {}).get("bbox_s1_ms_per", "N/A")
            row.append(f"{val:.1f}" if isinstance(val, float) else "N/A")
        bm25_str = f"{bm25_val:.1f}" if isinstance(bm25_val, float) else "N/A"
        print(f"{ds:<10} {bm25_str:<12} {row[0]:<12} {row[1]:<12} {row[2]:<12}", flush=True)

    print("\n--- 场景2：繁简变体 单条延迟(ms) ---", flush=True)
    print(f"\n{'DB大小':<10} {'BM25':<12} {'dims=3':<12} {'dims=4':<12} {'dims=5':<12}", flush=True)
    print("-" * 58, flush=True)
    for ds in DB_SIZES:
        bm25_key = f"db{ds}_bm25"
        bm25_val = results.get(bm25_key, {}).get("bm25_s2_ms_per", "N/A")
        row = []
        for nd in [3, 4, 5]:
            key = f"db{ds}_dims{nd}"
            val = results.get(key, {}).get("bbox_s2_ms_per", "N/A")
            row.append(f"{val:.1f}" if isinstance(val, float) else "N/A")
        bm25_str = f"{bm25_val:.1f}" if isinstance(bm25_val, float) else "N/A"
        print(f"{ds:<10} {bm25_str:<12} {row[0]:<12} {row[1]:<12} {row[2]:<12}", flush=True)


if __name__ == "__main__":
    main()