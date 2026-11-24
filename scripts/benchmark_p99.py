"""P99 压测脚本：构造 10 万条目，索引，跑 100 查询，报告延迟。

用法: PYTHONPATH="src;coordmatch-data/src" python scripts/benchmark_p99.py
"""
from __future__ import annotations
import csv
import json
import os
import random
import sqlite3
import time
from pathlib import Path

import numpy as np

from coordmatch.storage.schema import init_db
from coordmatch.storage.store import Store
from coordmatch.primitives.normalizer.normalizer import Normalizer
from coordmatch.engine.trie_index import TrieIndex
from coordmatch.engine.bloom_index import BloomIndex
from coordmatch.engine.inverted_index import InvertedIndex
from coordmatch.engine.matcher import recall, trie_recall, inverted_recall_with_window, ngram_recall, fuse_candidates
from coordmatch.engine.reranker import rerank
from coordmatch.core.contract import SEG_OFFSETS
from coordmatch.core.config import get_data_dir

from hardware_info import print_hardware_info, format_hardware_info


def generate_entries(n: int, chars: list[str], seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    return [
        "".join(rng.choices(chars, k=rng.randint(5, 15)))
        for _ in range(n)
    ]


def index_entries(
    entries: list[str], db_path: Path,
    char_id_map: dict[str, str],
    char_coord_map: dict[str, np.ndarray],
    space_version: str = "v1.0",
) -> sqlite3.Connection:
    conn = init_db(db_path)
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-64000")
    normalizer = Normalizer(skip_punctuation=True)
    s_start, s_end = SEG_OFFSETS["S"]
    placeholder = "??" * 10 + "?"

    kb_rows = []
    seg_rows = []
    char_set_rows = []
    for i, raw_text in enumerate(entries):
        norm = normalizer.normalize(raw_text)
        id_seq = [char_id_map.get(ch, placeholder) for ch in norm.text]
        eid = f"kb1_doc_{i:06d}"
        kb_rows.append((
            eid, "kb1", norm.text, raw_text, f"hash_{i:06d}",
            json.dumps(norm.offset_map.to_list(), ensure_ascii=False),
            f"doc:{i}", json.dumps(id_seq, ensure_ascii=False),
            space_version, "tn-v1.0", None, "normal" if all(ch in char_id_map for ch in norm.text) else "degraded",
        ))
        for pos, ch in enumerate(norm.text):
            if ch in char_id_map:
                s_code = char_id_map[ch][s_start:s_end]
                seg_rows.append(("S", s_code, eid, pos))
            char_set_rows.append((eid, ch))

    conn.executemany(
        "INSERT OR REPLACE INTO kb_entry (entry_id,kb_id,content_text,content_raw,"
        "content_hash,norm_offset_map,coord_seq_ref,id_sequence,"
        "space_version,text_norm_version,permissions,quality_flag) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        kb_rows,
    )
    conn.executemany(
        "INSERT OR IGNORE INTO seg_inverted (seg_name,seg_code,entry_id,position) VALUES (?,?,?,?)",
        seg_rows,
    )
    conn.executemany(
        "INSERT OR IGNORE INTO entry_char_set (entry_id,char) VALUES (?,?)",
        char_set_rows,
    )
    conn.commit()
    return conn


def load_char_data(data_dir: Path):
    char_id_map = {}
    with open(data_dir / "char_id_map.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            char_id_map[row["char"]] = row["coord_id"]
    char_coord_map = {}
    with open(data_dir / "char_coordinate.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            coords = [float(x) for x in row["coord_full"].split(";")]
            char_coord_map[row["char"]] = np.array(coords, dtype=np.float32)
    return char_id_map, char_coord_map


def run_benchmark(n_entries: int = 100000, n_queries: int = 100):
    import tracemalloc
    root = Path(__file__).resolve().parent.parent
    data_dir = get_data_dir()

    hw_info = print_hardware_info()

    print(f"[压测] 加载字符数据...")
    char_id_map, char_coord_map = load_char_data(data_dir)
    chars = list(char_id_map.keys())
    print(f"  字符数: {len(chars)}")

    print(f"[压测] 生成 {n_entries} 条目...")
    entries = generate_entries(n_entries, chars)

    db_path = root / "benchmark.db"
    if db_path.exists():
        db_path.unlink()

    tracemalloc.start()
    print(f"[压测] 索引 {n_entries} 条目...")
    t0 = time.time()
    conn = index_entries(entries, db_path, char_id_map, char_coord_map)
    t_index = time.time() - t0
    mem_index_peak = tracemalloc.get_traced_memory()[1]
    print(f"  索引耗时: {t_index:.2f}s ({n_entries / t_index:.0f} 条/s)")
    print(f"  DB 文件大小: {db_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"  索引 Python 峰值内存: {mem_index_peak / 1024 / 1024:.1f} MB")

    print(f"[压测] 构建 Trie + Bloom 索引...")
    t0 = time.time()
    cursor = conn.execute("SELECT entry_id, kb_id, id_sequence FROM kb_entry")
    all_entries = []
    for row in cursor:
        all_entries.append((row[0], row[1], json.loads(row[2])))
    trie = TrieIndex()
    trie.build_from_entries(all_entries)
    bloom = BloomIndex()
    bloom.build_from_entries(all_entries)
    inv = InvertedIndex()
    inv.build_from_entries(all_entries)
    t_build = time.time() - t0
    mem_build_peak = tracemalloc.get_traced_memory()[1]
    print(f"  构建耗时: {t_build:.2f}s")
    print(f"  构建 Python 峰值内存: {mem_build_peak / 1024 / 1024:.1f} MB")

    print(f"[压测] 生成 {n_queries} 查询...")
    queries = generate_entries(n_queries, chars, seed=99)

    print(f"[压测] 跑 {n_queries} 查询...")
    normalizer = Normalizer(skip_punctuation=True)
    latencies = []
    recall_times = []
    rerank_times = []
    trie_times = []
    inv_times = []
    n2_times = []
    n3_times = []
    zero_coord = np.zeros(192, dtype=np.float32)

    for qi, qtext in enumerate(queries):
        norm = normalizer.normalize(qtext)
        query_ids = [char_id_map.get(ch, "??*10+?") for ch in norm.text]
        query_coords = [char_coord_map.get(ch, zero_coord) for ch in norm.text]

        t0 = time.time()
        ct = trie_recall(query_ids, 200, None, trie)
        t_trie = (time.time() - t0) * 1000

        t0 = time.time()
        ci = inverted_recall_with_window(query_ids, 200, 10, None, None, inv)
        t_inv = (time.time() - t0) * 1000

        t0 = time.time()
        cn2 = ngram_recall(query_ids, 2, 200, None, bloom)
        t_n2 = (time.time() - t0) * 1000

        t0 = time.time()
        cn3 = ngram_recall(query_ids, 3, 200, None, bloom)
        t_n3 = (time.time() - t0) * 1000

        t0 = time.time()
        fused = fuse_candidates({"trie": ct, "inv": ci, "n2": cn2, "n3": cn3})
        t_fuse = (time.time() - t0) * 1000

        t_recall = t_trie + t_inv + t_n2 + t_n3 + t_fuse
        trie_times.append(t_trie)
        inv_times.append(t_inv)
        n2_times.append(t_n2)
        n3_times.append(t_n3)

        entry_coords = {}
        if fused:
            eids = [eid for eid, _ in fused]
            ph = ",".join("?" for _ in eids)
            for row in conn.execute(
                f"SELECT entry_id, content_text FROM kb_entry WHERE entry_id IN ({ph})",
                eids,
            ):
                entry_coords[row[0]] = [
                    char_coord_map.get(ch, zero_coord) for ch in row[1]
                ]
        t_recall = time.time() - t0

        t0 = time.time()
        results = rerank(query_coords, fused, entry_coords, top_k=10,
                         coarse_top_n=20, dtw_window=15)
        t_rerank = time.time() - t0

        latency_ms = (t_recall + t_rerank) * 1000
        latencies.append(latency_ms)
        recall_times.append(t_recall * 1000)
        rerank_times.append(t_rerank * 1000)

        if (qi + 1) % 10 == 0:
            print(f"  查询 {qi+1}/{n_queries}, 最近延迟: {latency_ms:.1f}ms")

    latencies.sort()
    recall_times.sort()
    rerank_times.sort()
    p50 = latencies[len(latencies) // 2]
    p99 = latencies[int(len(latencies) * 0.99)]
    mean = sum(latencies) / len(latencies)
    r_p99 = recall_times[int(len(recall_times) * 0.99)]
    rr_p99 = rerank_times[int(len(rerank_times) * 0.99)]
    t_p99 = sorted(trie_times)[int(len(trie_times) * 0.99)]
    i_p99 = sorted(inv_times)[int(len(inv_times) * 0.99)]
    n2_p99 = sorted(n2_times)[int(len(n2_times) * 0.99)]
    n3_p99 = sorted(n3_times)[int(len(n3_times) * 0.99)]

    print(f"\n[压测] 结果 ({n_entries} 条目, {n_queries} 查询):")
    print(f"  测试环境: {format_hardware_info(hw_info)}")
    print(f"  索引耗时: {t_index:.2f}s ({n_entries / t_index:.0f} 条/s)")
    print(f"  索引构建: {t_build:.2f}s")
    print(f"  DB 文件大小: {db_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"  Python 峰值内存: {mem_build_peak / 1024 / 1024:.1f} MB")
    print(f"  延迟 P50: {p50:.1f}ms")
    print(f"  延迟 P99: {p99:.1f}ms")
    print(f"  延迟均值: {mean:.1f}ms")
    print(f"  召回 P99: {r_p99:.1f}ms (Trie={t_p99:.1f} 倒排={i_p99:.1f} n2={n2_p99:.1f} n3={n3_p99:.1f})")
    print(f"  精排 P99: {rr_p99:.1f}ms")
    print(f"  P99 < 100ms: {'通过' if p99 < 100 else '超标'}")

    tracemalloc.stop()
    conn.close()
    if db_path.exists():
        db_path.unlink()

    return p99


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    q = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    run_benchmark(n, q)