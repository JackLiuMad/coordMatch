"""内存倒排索引优化后 bbox vs BM25 延迟对比测试。

测试 bbox(dims=5, 内存倒排索引) 的命中率和延迟，与 BM25 对比。
固定 idxs 确保不同 DB 规模下结果可比。
"""
from __future__ import annotations
import json, sqlite3, sys, time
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
FIXED_IDXS = list(range(0, 10000, 200))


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
    print("内存倒排索引优化后 bbox(dims=5) vs BM25 延迟对比测试", flush=True)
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
        bm25 = BM25Searcher(entries)

        t0 = time.time()
        bm25_s1_hits = 0
        for q in queries_s1:
            br = bm25.search(q, top_k=10)
            idx = idxs[queries_s1.index(q)]
            eid = f"entry_{idx:05d}"
            if eid in [f"entry_{i:05d}" for i, _ in br]:
                bm25_s1_hits += 1
        t1 = time.time()
        bm25_s1_per = (t1 - t0) / len(idxs) * 1000
        bm25_s1_rate = bm25_s1_hits / len(idxs) * 100
        print(f"  BM25 场景1: 命中率={bm25_s1_rate:.1f}%, {bm25_s1_per:.2f}ms/条", flush=True)

        t0 = time.time()
        bm25_s2_hits = 0
        for q in queries_s2:
            br = bm25.search(q, top_k=10)
            idx = idxs[queries_s2.index(q)]
            eid = f"entry_{idx:05d}"
            if eid in [f"entry_{i:05d}" for i, _ in br]:
                bm25_s2_hits += 1
        t1 = time.time()
        bm25_s2_per = (t1 - t0) / len(idxs) * 1000
        bm25_s2_rate = bm25_s2_hits / len(idxs) * 100
        print(f"  BM25 场景2: 命中率={bm25_s2_rate:.1f}%, {bm25_s2_per:.2f}ms/条", flush=True)

        results[f"db{db_size}_bm25"] = {
            "s1_rate": bm25_s1_rate, "s1_ms": round(bm25_s1_per, 2),
            "s2_rate": bm25_s2_rate, "s2_ms": round(bm25_s2_per, 2),
        }

        # --- bbox dims=5 (内存倒排索引) ---
        print(f"\n  bbox dims=5 (内存倒排索引)...", flush=True)
        engine = MatchEngine(
            data_dir=DATA_DIR, db_conn=conn,
            space_version="v1.0", text_norm_version="tn-v1.0",
            kb_id="kb-bench", recall_mode="bbox",
            bbox_n_dims=5,
        )

        t0 = time.time()
        bbox_s1_hits = 0
        for idx, q in zip(idxs, queries_s1):
            r = engine.match(q, user=user, top_k=10, top_n=100, scenario="text")
            eid = f"entry_{idx:05d}"
            if eid in [x.entry_id for x in r.results]:
                bbox_s1_hits += 1
        t1 = time.time()
        bbox_s1_per = (t1 - t0) / len(idxs) * 1000
        bbox_s1_rate = bbox_s1_hits / len(idxs) * 100
        print(f"  bbox dims=5 场景1: 命中率={bbox_s1_rate:.1f}%, {bbox_s1_per:.2f}ms/条", flush=True)

        t0 = time.time()
        bbox_s2_hits = 0
        for idx, q in zip(idxs, queries_s2):
            r = engine.match(q, user=user, top_k=10, top_n=100, scenario="text")
            eid = f"entry_{idx:05d}"
            if eid in [x.entry_id for x in r.results]:
                bbox_s2_hits += 1
        t1 = time.time()
        bbox_s2_per = (t1 - t0) / len(idxs) * 1000
        bbox_s2_rate = bbox_s2_hits / len(idxs) * 100
        print(f"  bbox dims=5 场景2: 命中率={bbox_s2_rate:.1f}%, {bbox_s2_per:.2f}ms/条", flush=True)

        results[f"db{db_size}_dims5_mem"] = {
            "s1_rate": bbox_s1_rate, "s1_ms": round(bbox_s1_per, 2),
            "s2_rate": bbox_s2_rate, "s2_ms": round(bbox_s2_per, 2),
        }

        conn.close()

    out_path = BENCH_DIR / "mem_inverted_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("bbox(dims=5, 内存倒排) vs BM25 对比汇总", flush=True)
    print("=" * 80, flush=True)

    print("\n--- 场景1：精确匹配 ---", flush=True)
    print(f"\n{'DB大小':<10} {'bbox命中率':<14} {'bbox延迟':<14} {'BM25命中率':<14} {'BM25延迟':<14} {'延迟比':<10}", flush=True)
    print("-" * 76, flush=True)
    for ds in DB_SIZES:
        d5 = results.get(f"db{ds}_dims5_mem", {})
        bm = results.get(f"db{ds}_bm25", {})
        ratio = f"{d5.get('s1_ms',0)/bm.get('s1_ms',1):.1f}x" if bm.get('s1_ms') else "N/A"
        print(f"{ds:<10} {d5.get('s1_rate','N/A'):<14} {str(d5.get('s1_ms','N/A'))+'ms':<14} {bm.get('s1_rate','N/A'):<14} {str(bm.get('s1_ms','N/A'))+'ms':<14} {ratio:<10}", flush=True)

    print("\n--- 场景2：繁简变体 ---", flush=True)
    print(f"\n{'DB大小':<10} {'bbox命中率':<14} {'bbox延迟':<14} {'BM25命中率':<14} {'BM25延迟':<14} {'命中率差':<10}", flush=True)
    print("-" * 76, flush=True)
    for ds in DB_SIZES:
        d5 = results.get(f"db{ds}_dims5_mem", {})
        bm = results.get(f"db{ds}_bm25", {})
        diff = f"+{d5.get('s2_rate',0)-bm.get('s2_rate',0):.0f}pp"
        print(f"{ds:<10} {d5.get('s2_rate','N/A'):<14} {str(d5.get('s2_ms','N/A'))+'ms':<14} {bm.get('s2_rate','N/A'):<14} {str(bm.get('s2_ms','N/A'))+'ms':<14} {diff:<10}", flush=True)


if __name__ == "__main__":
    main()