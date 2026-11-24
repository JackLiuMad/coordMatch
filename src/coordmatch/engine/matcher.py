"""L1.matcher.recall: 召回层主入口（T7）。

四路召回 + 融合：
  1. Trie 前缀匹配（S 段前缀）
  2. 分段倒排 + 位置窗口（seg_inverted 表）
  3. 2-gram 布隆过滤器
  4. 3-gram 布隆过滤器

融合按方案 §5.5.3：每路在自己候选集上 min-max 归一化，加权融合。
"""

from __future__ import annotations
import heapq

import sqlite3
from collections import defaultdict
from dataclasses import dataclass

from coordmatch.core.contract import SEG_OFFSETS, DEFAULT_RECALL_WEIGHTS
from .trie_index import TrieIndex
from .bloom_index import BloomIndex
from .inverted_index import InvertedIndex


@dataclass
class Candidate:
    """召回候选。"""
    entry_id: str
    raw_score: float
    matched_positions: list[int]


def trie_recall(
    query_ids: list[str], top_n: int = 200,
    allowed_kbs: set[str] | None = None,
    trie_index: TrieIndex | None = None,
) -> list[Candidate]:
    """Trie 前缀匹配召回（路 1）。

    raw_score = 命中字数量 / 查询字数量。
    """
    if trie_index is None or not query_ids:
        return []

    s_start, s_end = SEG_OFFSETS["S"]
    entry_hits: dict[str, int] = defaultdict(int)
    entry_positions: dict[str, list[int]] = defaultdict(list)

    for pos, qid in enumerate(query_ids):
        if len(qid) >= s_end:
            s_seg = qid[s_start:s_end]
            for eid in trie_index.search(s_seg, top_n, allowed_kbs):
                entry_hits[eid] += 1
                entry_positions[eid].append(pos)

    q_len = len(query_ids)
    candidates = [
        Candidate(eid, hits / q_len, entry_positions[eid])
        for eid, hits in entry_hits.items()
    ]
    return sorted(candidates, key=lambda c: c.raw_score, reverse=True)[:top_n]


def inverted_recall_with_window(
    query_ids: list[str], top_n: int = 200,
    window: int = 10, allowed_kbs: set[str] | None = None,
    db_conn: sqlite3.Connection | None = None,
    inverted_index: InvertedIndex | None = None,
) -> list[Candidate]:
    """分段倒排 + 位置窗口召回（路 2）。

    raw_score = seg_hits / (查询字数 × 4)。
    优先使用内存倒排索引（inverted_index），否则回退到 SQL 查询。
    """
    if not query_ids:
        return []

    if inverted_index is not None:
        results_map = inverted_index.query_batch(
            query_ids, window=window, kb_filter=allowed_kbs,
        )
        q_len = len(query_ids)
        top_items = heapq.nlargest(
            top_n, results_map.items(),
            key=lambda x: x[1],
        )
        return [
            Candidate(eid, cnt / (q_len * 4), [])
            for eid, cnt in top_items
        ]

    if db_conn is None:
        return []

    s_start, s_end = SEG_OFFSETS["S"]
    entry_hits: dict[str, int] = defaultdict(int)
    entry_positions: dict[str, list[int]] = defaultdict(list)

    kb_filter_sql = ""
    kb_params: list = []
    if allowed_kbs is not None:
        placeholders = ",".join("?" for _ in allowed_kbs)
        kb_filter_sql = f" AND kb_id IN ({placeholders})"
        kb_params = list(allowed_kbs)

    for q_pos, qid in enumerate(query_ids):
        if len(qid) < s_end:
            continue
        s_seg = qid[s_start:s_end]
        sql = (
            "SELECT si.entry_id, si.position FROM seg_inverted si "
            "JOIN kb_entry ke ON si.entry_id = ke.entry_id "
            "WHERE si.seg_name = 'S' AND si.seg_code = ? "
            f"AND ABS(si.position - ?) <= ?{kb_filter_sql}"
        )
        params = [s_seg, q_pos, window] + kb_params
        for row in db_conn.execute(sql, params):
            eid, e_pos = row[0], row[1]
            entry_hits[eid] += 1
            entry_positions[eid].append(e_pos)

    q_len = len(query_ids)
    candidates = [
        Candidate(eid, hits / (q_len * 4), list(set(entry_positions[eid])))
        for eid, hits in entry_hits.items()
    ]
    return heapq.nlargest(top_n, candidates, key=lambda c: c.raw_score)


def ngram_recall(
    query_ids: list[str], n: int, top_n: int = 200,
    allowed_kbs: set[str] | None = None,
    bloom_index: BloomIndex | None = None,
) -> list[Candidate]:
    """n-gram 布隆召回（路 3/4）。

    raw_score = 布隆命中比例。
    """
    if bloom_index is None or not query_ids:
        return []

    results = bloom_index.query(query_ids, n, top_n, allowed_kbs)
    return [
        Candidate(eid, ratio, [])
        for eid, ratio in results
    ]


def fuse_candidates(
    candidates_by_route: dict[str, list[Candidate]],
    weights: dict[str, float] | None = None,
    top_n: int = 200,
) -> list[tuple[str, float]]:
    """召回融合（方案 §5.5.3）。

    每路在自己候选集上 min-max 归一化，加权融合：
      fused = 1 − ∏(1 − w_route × score_norm_route)

    Returns:
        [(entry_id, fused_score), ...] 按 fused 降序，至多 top_n。
    """
    if weights is None:
        weights = DEFAULT_RECALL_WEIGHTS

    all_entry_ids: set[str] = set()
    for cands in candidates_by_route.values():
        for c in cands:
            all_entry_ids.add(c.entry_id)

    normalized: dict[str, dict[str, float]] = {}
    for route, cands in candidates_by_route.items():
        if not cands:
            continue
        scores = [c.raw_score for c in cands]
        min_s, max_s = min(scores), max(scores)
        std_zero = (max_s - min_s) < 1e-9

        route_norm: dict[str, float] = {}
        if not std_zero:
            for c in cands:
                route_norm[c.entry_id] = (c.raw_score - min_s) / (max_s - min_s)
        normalized[route] = route_norm

    fused_scores: dict[str, float] = {}
    for eid in all_entry_ids:
        product = 1.0
        for route, w in weights.items():
            route_norm = normalized.get(route, {})
            score_norm = route_norm.get(eid, 0.0)
            product *= (1.0 - w * score_norm)
        fused_scores[eid] = 1.0 - product

    return sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]


def recall(
    query_ids: list[str], top_n: int = 200,
    allowed_kbs: set[str] | None = None,
    trie_index: TrieIndex | None = None,
    bloom_index: BloomIndex | None = None,
    inverted_index: InvertedIndex | None = None,
    db_conn: sqlite3.Connection | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[list[tuple[str, float]], dict[str, list[int]]]:
    """四路召回 + 融合主入口。

    Returns:
        ([(entry_id, fused_score), ...], {entry_id → matched_positions})
        按 fused 降序，至多 top_n。
    """
    cand_trie = trie_recall(query_ids, top_n, allowed_kbs, trie_index)
    cand_inv = inverted_recall_with_window(
        query_ids, top_n, window=10, allowed_kbs=allowed_kbs,
        db_conn=db_conn, inverted_index=inverted_index,
    )
    cand_n2 = ngram_recall(query_ids, 2, top_n, allowed_kbs, bloom_index)
    cand_n3 = ngram_recall(query_ids, 3, top_n, allowed_kbs, bloom_index)

    matched_pos: dict[str, list[int]] = {}
    for c in cand_trie:
        if c.matched_positions:
            matched_pos[c.entry_id] = c.matched_positions

    fused = fuse_candidates(
        {"trie": cand_trie, "inv": cand_inv, "n2": cand_n2, "n3": cand_n3},
        weights=weights, top_n=top_n,
    )
    return fused, matched_pos