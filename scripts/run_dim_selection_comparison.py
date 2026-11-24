"""对比测试：全局方差选维 vs 动态极差选维（内存加速版）。

核心优化：预加载char→entry_ids映射到内存，完全避免SQL查询。

用法:
    python scripts/run_dim_selection_comparison.py
"""

from __future__ import annotations
import json
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "coordmatch-data" / "src"))

from coordmatch.engine.bbox_recall import GPR_END, S_START, S_END
from coordmatch.primitives.normalizer.normalizer import Normalizer

DATA_DIR = ROOT / "coordmatch-data" / "src" / "coordmatch_data" / "data"
BENCH_DIR = ROOT / "data" / "benchmark_bbox"

N_QUERIES = 1000
MARGIN = 0.005

random.seed(42)
np.random.seed(42)


def load_char_coord_map() -> dict[str, np.ndarray]:
    import csv
    coord_path = DATA_DIR / "char_coordinate.csv"
    char_coord_map = {}
    with open(coord_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            char = row[0]
            coord_full = np.array([float(x) for x in row[2].split(";")])
            char_coord_map[char] = coord_full
    return char_coord_map


def load_char_to_entries(conn) -> dict[str, set[str]]:
    char_to_entries = {}
    cursor = conn.execute("SELECT char, entry_id FROM entry_char_set")
    for char, entry_id in cursor:
        if char not in char_to_entries:
            char_to_entries[char] = set()
        char_to_entries[char].add(entry_id)
    return char_to_entries


def load_entry_kb_map(conn) -> dict[str, str]:
    eid_to_kb = {}
    cursor = conn.execute("SELECT entry_id, kb_id FROM kb_entry")
    for entry_id, kb_id in cursor:
        eid_to_kb[entry_id] = kb_id
    return eid_to_kb


def select_dims_global(all_coords):
    variances = np.var(all_coords, axis=0)
    return list(np.argsort(-variances)[:3])


def select_dims_dynamic(query_coords):
    coords = np.array(query_coords)
    ranges = coords.max(axis=0) - coords.min(axis=0)
    sorted_dims = np.argsort(-ranges)

    top3 = list(sorted_dims[:3])

    has_gpr = any(d < GPR_END for d in top3)
    has_s = any(S_START <= d < S_END for d in top3)

    if has_gpr and has_s:
        return [int(d) for d in top3]

    if not has_gpr:
        best_gpr = None
        for d in sorted_dims:
            if d < GPR_END:
                best_gpr = int(d)
                break
        if best_gpr is not None:
            min_idx = min(range(3), key=lambda i: ranges[top3[i]])
            top3[min_idx] = best_gpr

    has_s = any(S_START <= d < S_END for d in top3)
    if not has_s:
        best_s = None
        for d in sorted_dims:
            if S_START <= d < S_END:
                best_s = int(d)
                break
        if best_s is not None:
            min_idx = min(range(3), key=lambda i: ranges[top3[i]])
            top3[min_idx] = best_s

    return [int(d) for d in top3]


def mem_query(query_coords, dims, all_chars, all_coords, char_to_entries, margin, top_n=200):
    q_len = len(query_coords)
    all_proj = all_coords[:, dims]
    entry_hit_count = {}

    for i in range(q_len):
        qp = query_coords[i][dims]
        diff = np.abs(all_proj - qp)
        in_range = np.all(diff <= margin, axis=1)
        neighbors = all_chars[in_range]

        for c in neighbors:
            c_str = str(c)
            if c_str in char_to_entries:
                for eid in char_to_entries[c_str]:
                    entry_hit_count[eid] = entry_hit_count.get(eid, 0) + 1

    if not entry_hit_count:
        return []

    results = [(eid, count / q_len) for eid, count in entry_hit_count.items()]
    results.sort(key=lambda x: -x[1])
    return results[:top_n]


def count_correct_chars(query_coords, dims, target_chars, all_chars, all_coords, margin):
    all_proj = all_coords[:, dims]
    target_set = set(target_chars)
    hit = 0
    for qc in query_coords:
        qp = qc[dims]
        diff = np.abs(all_proj - qp)
        in_range = np.all(diff <= margin, axis=1)
        neighbors = set(str(c) for c in all_chars[in_range])
        hit += len(target_set & neighbors)
    return hit


def run_comparison():
    print("=" * 70, flush=True)
    print("对比测试：全局方差选维 vs 动态极差选维", flush=True)
    print("=" * 70, flush=True)

    print("\n[1] 加载坐标数据...", flush=True)
    char_coord_map = load_char_coord_map()
    all_chars = np.array(list(char_coord_map.keys()))
    all_coords = np.array([char_coord_map[c] for c in all_chars])
    print(f"  字数: {len(char_coord_map)}", flush=True)

    print("\n[2] 加载测试条目...", flush=True)
    entries_path = BENCH_DIR / "entries.json"
    with open(entries_path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    print(f"  条目数: {len(entries)}", flush=True)

    db_path = BENCH_DIR / "bench_main.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-65536")

    print("\n[3] 预加载内存索引...", flush=True)
    char_to_entries = load_char_to_entries(conn)
    print(f"  char_to_entries: {len(char_to_entries)} 字", flush=True)

    normalizer = Normalizer(skip_punctuation=True)
    query_indices = random.sample(range(len(entries)), min(N_QUERIES, len(entries)))

    g_dims = select_dims_global(all_coords)
    print(f"\n[4] 全局方差选维固定维度: {g_dims}", flush=True)

    global_volumes = []
    dynamic_volumes = []
    global_correct_chars = []
    dynamic_correct_chars = []
    global_correct_entries = []
    dynamic_correct_entries = []
    dynamic_dims_stats = {}

    for i, idx in enumerate(query_indices):
        query = entries[idx]
        expected_id = f"entry_{idx:05d}"

        norm = normalizer.normalize(query)
        query_chars = [c for c in norm.text if c in char_coord_map]
        if not query_chars:
            continue

        query_coords = [char_coord_map[c] for c in query_chars]

        cursor = conn.execute(
            "SELECT DISTINCT char FROM entry_char_set WHERE entry_id = ?",
            [expected_id],
        )
        target_chars = [row[0] for row in cursor]

        g_vol = (2 * MARGIN) ** len(g_dims)
        global_volumes.append(g_vol)
        g_cc = count_correct_chars(query_coords, g_dims, target_chars, all_chars, all_coords, MARGIN)
        global_correct_chars.append(g_cc)
        g_results = mem_query(query_coords, g_dims, all_chars, all_coords, char_to_entries, MARGIN)
        global_correct_entries.append(1 if expected_id in [eid for eid, _ in g_results] else 0)

        d_dims = select_dims_dynamic(query_coords)
        d_vol = (2 * MARGIN) ** len(d_dims)
        dynamic_volumes.append(d_vol)
        d_cc = count_correct_chars(query_coords, d_dims, target_chars, all_chars, all_coords, MARGIN)
        dynamic_correct_chars.append(d_cc)
        d_results = mem_query(query_coords, d_dims, all_chars, all_coords, char_to_entries, MARGIN)
        dynamic_correct_entries.append(1 if expected_id in [eid for eid, _ in d_results] else 0)

        for d in d_dims:
            dynamic_dims_stats[d] = dynamic_dims_stats.get(d, 0) + 1

        if (i + 1) % 200 == 0:
            print(f"  进度: {i+1}/{len(query_indices)}", flush=True)

    n = len(query_indices)

    print("\n" + "=" * 70, flush=True)
    print("对比测试报告", flush=True)
    print("=" * 70, flush=True)

    print(f"\n查询数: {n}")
    print(f"margin: {MARGIN}")

    print(f"\n{'指标':<30} {'全局方差选维':<20} {'动态极差选维':<20}")
    print("-" * 70)
    print(f"{'平均包围盒体积':<30} {np.mean(global_volumes):.2e}{'':<12} {np.mean(dynamic_volumes):.2e}")
    print(f"{'bbox内命中正确字(均值)':<30} {np.mean(global_correct_chars):.1f}{'':<16} {np.mean(dynamic_correct_chars):.1f}")
    print(f"{'bbox内命中正确字(>0比例)':<30} {np.mean(np.array(global_correct_chars) > 0) * 100:.1f}%{'':<14} {np.mean(np.array(dynamic_correct_chars) > 0) * 100:.1f}%")
    print(f"{'bbox召回正确条目数':<30} {sum(global_correct_entries)}/{n}{'':<12} {sum(dynamic_correct_entries)}/{n}")
    print(f"{'bbox召回正确条目率':<30} {sum(global_correct_entries)/n*100:.1f}%{'':<14} {sum(dynamic_correct_entries)/n*100:.1f}%")

    print(f"\n动态选维维度使用统计 (Top-10):")
    sorted_dims = sorted(dynamic_dims_stats.items(), key=lambda x: -x[1])[:10]
    for dim, count in sorted_dims:
        seg = "G/P/R" if dim < GPR_END else ("S" if S_START <= dim < S_END else "L/C")
        print(f"  dim{dim} ({seg}段): {count}次 ({count/n*100:.1f}%)")

    gpr_count = sum(1 for d in dynamic_dims_stats if d < GPR_END)
    s_count = sum(1 for d in dynamic_dims_stats if S_START <= d < S_END)
    print(f"\n动态选维覆盖段: G/P/R段={gpr_count}个维度, S段={s_count}个维度")

    report = {
        "n_queries": n,
        "margin": MARGIN,
        "global": {
            "fixed_dims": g_dims,
            "avg_bbox_volume": float(np.mean(global_volumes)),
            "avg_correct_chars": float(np.mean(global_correct_chars)),
            "correct_char_nonzero_rate": float(np.mean(np.array(global_correct_chars) > 0)),
            "correct_entries": sum(global_correct_entries),
            "correct_entry_rate": sum(global_correct_entries) / n,
        },
        "dynamic": {
            "avg_bbox_volume": float(np.mean(dynamic_volumes)),
            "avg_correct_chars": float(np.mean(dynamic_correct_chars)),
            "correct_char_nonzero_rate": float(np.mean(np.array(dynamic_correct_chars) > 0)),
            "correct_entries": sum(dynamic_correct_entries),
            "correct_entry_rate": sum(dynamic_correct_entries) / n,
            "dims_stats": {int(k): v for k, v in sorted_dims},
        },
    }

    report_path = BENCH_DIR / "dim_selection_comparison_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {report_path}", flush=True)

    conn.close()


if __name__ == "__main__":
    run_comparison()