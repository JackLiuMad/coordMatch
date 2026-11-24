#!/usr/bin/env python
"""韩语数据生成脚本（Phase 5 离线预处理）。

遵循架构师铁律 T1：所有特征计算在此脚本中完成，核心引擎只查表。

生成三个CSV文件：
  - ko_word_features.csv：音节特征表
  - ko_word_coordinate.csv：音节坐标表（192维）
  - ko_word_id_map.csv：音节ID映射表

韩语G/P/R/S四段方案：
  G段: 音节字符 N-gram 哈希（2-gram 1024类 + 3-gram 1024类）
  P段: 韩语音素分类（初声6类 + 中声6类）
  R段: 初声语义哈希6类 + 终声分类8类
  S段: 确定性哈希降级（L1=25类, L2/L3/L4=0）

数据源：生成全部 11,172 个现代 Hangul 音节（U+AC00~U+D7A3）。
无需外部数据依赖，完全确定性可复现。
"""

from __future__ import annotations
import csv
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from coordmatch.primitives.sphere_code import sphere_code
from coordmatch.primitives.distance import l2_normalize
from coordmatch.primitives.id_encoder import to_base36

# ── 常量 ──
G_2GRAM_COUNT = 1024
G_3GRAM_COUNT = 1024
P_CONSONANT_COUNT = 6
P_VOWEL_COUNT = 6
R_INITIAL_SEMANTIC_COUNT = 6
R_FINAL_CLASS_COUNT = 8
S_L1_COUNT = 25

BLOCK_WEIGHTS = {"g": 0.05, "p": 0.05, "r": 0.10, "s": 0.25, "l": 0.0, "c": 0.0}

_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Hangul 音节范围
HANGUL_START = 0xAC00
HANGUL_END = 0xD7A3  # inclusive
HANGUL_COUNT = HANGUL_END - HANGUL_START + 1  # 11172

# 初声（19个）→ 6类分类（按发音部位）
# ㄱ(0)ㄲ(1)ㄴ(2)ㄷ(3)ㄸ(4)ㄹ(5)ㅁ(6)ㅂ(7)ㅃ(8)ㅅ(9)ㅆ(10)ㅇ(11)ㅈ(12)ㅉ(13)ㅊ(14)ㅋ(15)ㅌ(16)ㅍ(17)ㅎ(18)
INITIAL_CLASS = [0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 3, 3, 3, 0, 1, 2, 4]
# 0=软腭(ㄱㄲㅋ), 1=齿龈(ㄴㄷㄸㄹㅌ), 2=双唇(ㅁㅂㅍ), 3=擦音/腭音(ㅅㅆㅈㅉㅊ), 4=声门/软腭鼻(ㅇㅎ)

# 中声（21个）→ 6类分类（按发音特征）
# ㅏ(0)ㅐ(1)ㅑ(2)ㅒ(3)ㅓ(4)ㅔ(5)ㅕ(6)ㅖ(7)ㅗ(8)ㅘ(9)ㅙ(10)ㅚ(11)ㅛ(12)ㅜ(13)ㅝ(14)ㅞ(15)ㅟ(16)ㅠ(17)ㅡ(18)ㅢ(19)ㅣ(20)
MEDIAL_CLASS = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]
# 0=a系(ㅏㅐㅑㅒ), 1=eo系(ㅓㅔㅕㅖ), 2=o系(ㅗㅘㅙㅚㅛ), 3=u系(ㅜㅝㅞㅟㅠ), 4=eu/i系(ㅡㅢㅣ)

# 终声（28个，0=无终声）→ 8类分类
# (无)(0)ㄱ(1)ㄲ(2)ㄳ(3)ㄴ(4)ㄵ(5)ㄶ(6)ㄷ(7)ㄹ(8)ㄺ(9)ㄻ(10)ㄼ(11)ㄽ(12)ㄾ(13)ㄿ(14)ㅀ(15)ㅁ(16)ㅂ(17)ㅄ(18)ㅅ(19)ㅆ(20)ㅇ(21)ㅈ(22)ㅊ(23)ㅋ(24)ㅌ(25)ㅍ(26)ㅎ(27)
FINAL_CLASS = [0, 1, 1, 2, 2, 2, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 6, 3, 3, 7, 3, 3, 7, 3, 7, 7]
# 0=无终声, 1=ㄱㄲ, 2=ㄴㄳㄵㄶ, 3=ㄷㅅㅆㅈㅊㅌ, 4=ㄹㄺㄻㄼㄽㄾㄿㅀ, 5=ㅁ, 6=ㅂㅄ, 7=ㅇㅋㅍㅎ

# IF_COMBINE: (consonant_class, vowel_class) → Base36 1字符
IF_COMBINE_KO = {
    (i, j): _BASE36[i * P_VOWEL_COUNT + j]
    for i in range(P_CONSONANT_COUNT)
    for j in range(P_VOWEL_COUNT)
}


def deterministic_hash_int(s: str, mod: int) -> int:
    h = hashlib.sha256(s.encode('utf-8')).hexdigest()
    return int(h[:8], 16) % mod


def decompose_syllable(cp: int) -> tuple[int, int, int]:
    """将 Hangul 音节 Unicode 码点分解为 (初声索引, 中声索引, 终声索引)。"""
    s = cp - HANGUL_START
    initial = s // 588
    medial = (s % 588) // 28
    final = s % 28
    return initial, medial, final


# ── 球面码表预生成 ──
def precompute_sphere_code_tables():
    tables = {}
    tables['g_2gram'] = sphere_code(4, G_2GRAM_COUNT)
    tables['g_3gram'] = sphere_code(4, G_3GRAM_COUNT)
    tables['p_consonant'] = sphere_code(4, P_CONSONANT_COUNT)
    tables['p_vowel'] = sphere_code(4, P_VOWEL_COUNT)
    tables['r_initial_semantic'] = sphere_code(8, R_INITIAL_SEMANTIC_COUNT)
    tables['r_final_class'] = sphere_code(8, R_FINAL_CLASS_COUNT)
    return tables


# ── G段计算 ──
def compute_g_features(syllable: str) -> dict:
    w = syllable
    bigrams = [w[i:i+2] for i in range(len(w) - 1)] if len(w) >= 2 else [w]
    trigrams = [w[i:i+3] for i in range(len(w) - 2)] if len(w) >= 3 else [w]
    bigram_classes = [deterministic_hash_int(bg, G_2GRAM_COUNT) for bg in bigrams]
    trigram_classes = [deterministic_hash_int(tg, G_3GRAM_COUNT) for tg in trigrams]
    g_2gram_main = int(np.mean(bigram_classes)) % 36
    g_3gram_main = int(np.mean(trigram_classes)) % 36
    return {
        'bigram_classes': bigram_classes,
        'trigram_classes': trigram_classes,
        'g_2gram_main': g_2gram_main,
        'g_3gram_main': g_3gram_main,
    }


def compute_g_coordinate(gf: dict, tables: dict) -> np.ndarray:
    g1 = np.mean([tables['g_2gram'][c] for c in gf['bigram_classes']], axis=0)
    g2 = np.mean([tables['g_3gram'][c] for c in gf['trigram_classes']], axis=0)
    g_raw = np.concatenate([g1, g2])
    g_norm = l2_normalize(g_raw)
    return np.ascontiguousarray((g_norm * BLOCK_WEIGHTS['g']).astype(np.float32))


# ── P段计算 ──
def compute_p_features(cp: int) -> dict:
    initial_idx, medial_idx, final_idx = decompose_syllable(cp)
    consonant_class = INITIAL_CLASS[initial_idx]
    vowel_class = MEDIAL_CLASS[medial_idx]
    return {
        'consonant_class': consonant_class,
        'vowel_class': vowel_class,
        'initial_idx': initial_idx,
        'medial_idx': medial_idx,
    }


def compute_p_coordinate(pf: dict, tables: dict) -> np.ndarray:
    p1 = tables['p_consonant'][pf['consonant_class']].copy()
    p2 = tables['p_vowel'][pf['vowel_class']].copy()
    p_raw = np.concatenate([p1, p2])
    p_norm = l2_normalize(p_raw)
    return np.ascontiguousarray((p_norm * BLOCK_WEIGHTS['p']).astype(np.float32))


# ── R段计算 ──
def compute_r_features(syllable: str, cp: int) -> dict:
    initial_idx, medial_idx, final_idx = decompose_syllable(cp)
    initial_semantic = deterministic_hash_int(syllable, R_INITIAL_SEMANTIC_COUNT)
    final_class = FINAL_CLASS[final_idx]
    return {
        'initial_semantic': initial_semantic,
        'final_class': final_class,
    }


def compute_r_coordinate(rf: dict, tables: dict) -> np.ndarray:
    r1 = tables['r_initial_semantic'][rf['initial_semantic']].copy()
    r2 = tables['r_final_class'][rf['final_class']].copy()
    r_raw = np.concatenate([r1, r2])
    r_norm = l2_normalize(r_raw)
    return np.ascontiguousarray((r_norm * BLOCK_WEIGHTS['r']).astype(np.float32))


# ── S段计算（降级方案）──
def compute_s_features(syllable: str) -> dict:
    l1_id = deterministic_hash_int(syllable, S_L1_COUNT)
    return {
        'l1_id': l1_id, 'l2_id': 0, 'l3_id': 0, 'l4_id': 0,
        'is_oov_s': False, 'is_polysemy': False,
    }


def compute_s_coordinate(sf: dict) -> np.ndarray:
    l1_dim = 16
    l1_vec = np.zeros(l1_dim, dtype=np.float32)
    idx = sf['l1_id'] if sf['l1_id'] < l1_dim else deterministic_hash_int(str(sf['l1_id']), l1_dim)
    l1_vec[idx] = 1.0
    l2_vec = np.zeros(8, dtype=np.float32)
    l3_vec = np.zeros(6, dtype=np.float32)
    l4_vec = np.zeros(2, dtype=np.float32)
    s_raw = np.concatenate([l1_vec, l2_vec, l3_vec, l4_vec])
    s_norm = l2_normalize(s_raw)
    return np.ascontiguousarray((s_norm * BLOCK_WEIGHTS['s']).astype(np.float32))


# ── ID编码 ──
def encode_ko_id(gf: dict, pf: dict, rf: dict, sf: dict) -> str:
    g = f"{_BASE36[gf['g_2gram_main']]}{_BASE36[gf['g_3gram_main']]}"
    p0 = IF_COMBINE_KO.get((pf['consonant_class'], pf['vowel_class']), '0')
    p = f"{p0}0"
    r = f"{rf['initial_semantic']}{rf['final_class']:02d}"
    s0 = to_base36(sf['l1_id'], 1)
    s1 = to_base36(sf['l2_id'] % (36**2), 2)
    s2 = to_base36(sf['l3_id'] % (36**3), 3)
    s = f"{s0}{s1}{s2}"
    return f"{g}{p}{r}{s}00000000"


# ── 主流程 ──
def main():
    print("=== 韩语数据生成脚本（Phase 5）===")
    print()

    print(f"[1/6] 生成全部 Hangul 音节列表 ({HANGUL_COUNT} 个)...")
    syllables = [chr(cp) for cp in range(HANGUL_START, HANGUL_END + 1)]
    syllables.append("영")  # 确保原点在列表中（영 = U+C601，已在范围内）
    # 去重并排序
    syllables = sorted(set(syllables))
    print(f"  总音节数: {len(syllables)}")

    print("[2/6] 预生成 G/P/R 段球面码表...")
    tables = precompute_sphere_code_tables()

    print("[3/6] 计算所有音节特征 (G/P/R/S)...")
    all_features = []
    for i, syllable in enumerate(syllables):
        cp = ord(syllable)
        gf = compute_g_features(syllable)
        pf = compute_p_features(cp)
        rf = compute_r_features(syllable, cp)
        sf = compute_s_features(syllable)
        all_features.append({
            'syllable': syllable, 'g': gf, 'p': pf, 'r': rf, 's': sf,
        })
        if (i + 1) % 5000 == 0:
            print(f"  已处理 {i + 1}/{len(syllables)}")
    print(f"  特征计算完成: {len(all_features)} 个音节")

    print("[4/6] 计算坐标 + ID编码...")
    coords = []
    id_maps = []
    feat_rows = []
    for i, feat in enumerate(all_features):
        syl = feat['syllable']
        gc = compute_g_coordinate(feat['g'], tables)
        pc = compute_p_coordinate(feat['p'], tables)
        rc = compute_r_coordinate(feat['r'], tables)
        sc = compute_s_coordinate(feat['s'])
        lc = np.zeros(64, dtype=np.float32)
        cc = np.zeros(64, dtype=np.float32)
        full = np.ascontiguousarray(
            np.concatenate([gc, pc, rc, sc, lc, cc]).astype(np.float32)
        )
        cid = encode_ko_id(feat['g'], feat['p'], feat['r'], feat['s'])
        coords.append({
            'word': syl, 'coord_s': sc, 'coord_full': full,
            'coord_id': cid,
        })
        id_maps.append({'word': syl, 'coord_id': cid})
        feat_rows.append({
            'word': syl,
            'g_2gram_hash': feat['g']['g_2gram_main'],
            'g_3gram_hash': feat['g']['g_3gram_main'],
            'consonant_class': feat['p']['consonant_class'],
            'vowel_class': feat['p']['vowel_class'],
            'initial_idx': feat['p']['initial_idx'],
            'medial_idx': feat['p']['medial_idx'],
            'initial_semantic': feat['r']['initial_semantic'],
            'final_class': feat['r']['final_class'],
            'l1_id': feat['s']['l1_id'],
        })
        if (i + 1) % 5000 == 0:
            print(f"  已处理 {i + 1}/{len(syllables)}")

    print("[5/6] 以 '영' 为原点平移...")
    zero_idx = None
    for i, c in enumerate(coords):
        if c['word'] == '영':
            zero_idx = i
            break
    if zero_idx is not None:
        origin = coords[zero_idx]['coord_full'].copy()
        for c in coords:
            c['coord_full'] = np.ascontiguousarray(
                (c['coord_full'] - origin).astype(np.float32)
            )
        print("  原点 '영' 平移完成")
    else:
        print("  警告: '영' 不在列表中，跳过平移")

    print("[6/6] 输出 CSV 文件...")
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..',
        'coordmatch-data', 'src', 'coordmatch_data', 'data', 'ko'
    )
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    fp = os.path.join(out_dir, 'ko_word_features.csv')
    with open(fp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow([
            'word', 'g_2gram_hash', 'g_3gram_hash',
            'consonant_class', 'vowel_class',
            'initial_idx', 'medial_idx',
            'initial_semantic', 'final_class',
            'l1_id',
        ])
        for r in feat_rows:
            wr.writerow([
                r['word'], r['g_2gram_hash'], r['g_3gram_hash'],
                r['consonant_class'], r['vowel_class'],
                r['initial_idx'], r['medial_idx'],
                r['initial_semantic'], r['final_class'],
                r['l1_id'],
            ])
    print(f"  {fp} ({len(feat_rows)} 行)")

    cp_path = os.path.join(out_dir, 'ko_word_coordinate.csv')
    with open(cp_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['word', 'coord_s', 'coord_full', 'coord_id'])
        for c in coords:
            cs = ';'.join(f'{v:.8f}' for v in c['coord_s'])
            cf = ';'.join(f'{v:.8f}' for v in c['coord_full'])
            wr.writerow([c['word'], cs, cf, c['coord_id']])
    print(f"  {cp_path} ({len(coords)} 行)")

    ip = os.path.join(out_dir, 'ko_word_id_map.csv')
    with open(ip, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['word', 'coord_id'])
        for r in id_maps:
            wr.writerow([r['word'], r['coord_id']])
    print(f"  {ip} ({len(id_maps)} 行)")

    print()
    print("=== 韩语数据生成完成 ===")
    print(f"总音节数: {len(syllables)}")


if __name__ == '__main__':
    main()