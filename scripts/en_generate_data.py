#!/usr/bin/env python
"""英文数据生成脚本（Phase 2 离线预处理）。

遵循架构师铁律 T1：所有 N-gram、CMUdict、WordNet、Porter Stemmer 计算
都在此脚本中完成，核心引擎只查表。

生成三个CSV文件：
  - en_word_features.csv：单词特征表
  - en_word_coordinate.csv：单词坐标表（192维）
  - en_word_id_map.csv：单词ID映射表
"""

from __future__ import annotations
import hashlib
import csv
import os
import sys
import numpy as np

import nltk
from nltk.corpus import cmudict
from nltk.corpus import wordnet as wn
from nltk.stem import PorterStemmer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from coordmatch.primitives.sphere_code import sphere_code
from coordmatch.primitives.distance import l2_normalize
from coordmatch.primitives.id_encoder import to_base36

G_2GRAM_COUNT = 1024
G_3GRAM_COUNT = 1024
P_CONSONANT_COUNT = 6
P_VOWEL_COUNT = 6
R_STEM_SEMANTIC_COUNT = 6
R_AFFIX_TYPE_COUNT = 8
S_L1_COUNT = 25

BLOCK_WEIGHTS = {"g": 0.05, "p": 0.05, "r": 0.10, "s": 0.25, "l": 0.0, "c": 0.0}

CONSONANT_CLASS = {
    'B': 0, 'P': 0, 'M': 0, 'F': 0, 'V': 0,
    'T': 1, 'D': 1, 'S': 1, 'Z': 1, 'N': 1, 'L': 1, 'TH': 1, 'DH': 1,
    'K': 2, 'G': 2, 'NG': 2, 'HH': 2,
    'CH': 3, 'JH': 3, 'SH': 3, 'ZH': 3, 'R': 3, 'Y': 3,
    'W': 5,
}

VOWEL_CLASS = {
    'IH': 0, 'EH': 0, 'AH': 0, 'UH': 0,
    'IY': 1, 'UW': 1, 'AA': 1, 'ER': 1,
    'EY': 2, 'AY': 2, 'OW': 2, 'AW': 2, 'OY': 2,
    'AX': 3,
}

WORDNET_NOUN_TOPS = [
    'noun.Tops', 'noun.act', 'noun.animal', 'noun.artifact',
    'noun.attribute', 'noun.body', 'noun.cognition', 'noun.communication',
    'noun.event', 'noun.feeling', 'noun.food', 'noun.group',
    'noun.location', 'noun.motive', 'noun.object', 'noun.person',
    'noun.phenomenon', 'noun.plant', 'noun.possession', 'noun.process',
    'noun.quantity', 'noun.relation', 'noun.shape', 'noun.state',
    'noun.substance',
]
L1_NAME_TO_ID = {name: i for i, name in enumerate(WORDNET_NOUN_TOPS)}

_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IF_COMBINE_EN = {
    (i, j): _BASE36[i * P_VOWEL_COUNT + j]
    for i in range(P_CONSONANT_COUNT)
    for j in range(P_VOWEL_COUNT)
}


def deterministic_hash_int(s: str, mod: int) -> int:
    h = hashlib.sha256(s.encode('utf-8')).hexdigest()
    return int(h[:8], 16) % mod


def precompute_sphere_code_tables():
    tables = {}
    tables['g_2gram'] = sphere_code(4, G_2GRAM_COUNT)
    tables['g_3gram'] = sphere_code(4, G_3GRAM_COUNT)
    tables['p_consonant'] = sphere_code(4, P_CONSONANT_COUNT)
    tables['p_vowel'] = sphere_code(4, P_VOWEL_COUNT)
    tables['r_stem_semantic'] = sphere_code(8, R_STEM_SEMANTIC_COUNT)
    tables['r_affix_type'] = sphere_code(8, R_AFFIX_TYPE_COUNT)
    return tables


def compute_g_features(word: str) -> dict:
    w = word.lower()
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


def compute_p_features(word: str, cmu: dict) -> dict:
    phonemes_raw = cmu.get(word.lower(), [])
    if not phonemes_raw:
        return _estimate_p_oov(word)
    plist = phonemes_raw[0] if isinstance(phonemes_raw[0], list) else phonemes_raw
    consonant_class = 4
    for p in plist:
        pc = p.rstrip('012')
        if pc in CONSONANT_CLASS:
            consonant_class = CONSONANT_CLASS[pc]
            break
    vowel_class = 5
    for p in plist:
        pc = p.rstrip('012')
        if pc in VOWEL_CLASS:
            vowel_class = VOWEL_CLASS[pc]
            break
    stress_code = 0
    for p in plist:
        if p.endswith('1'):
            stress_code = 1
            break
        elif p.endswith('2'):
            stress_code = 2
            break
    return {
        'consonant_class': consonant_class,
        'vowel_class': vowel_class,
        'stress_code': stress_code,
        'is_oov_p': False,
    }


def _estimate_p_oov(word: str) -> dict:
    w = word.lower()
    if not w:
        return {'consonant_class': 4, 'vowel_class': 5, 'stress_code': 0, 'is_oov_p': True}
    first = w[0]
    cls_map = {
        'b': 0, 'p': 0, 'm': 0, 'f': 0, 'v': 0,
        't': 1, 'd': 1, 's': 1, 'z': 1, 'n': 1, 'l': 1,
        'k': 2, 'g': 2, 'h': 2,
        'c': 1, 'j': 3, 'q': 2, 'x': 1, 'w': 5, 'y': 3, 'r': 3,
    }
    vowels = {'a', 'e', 'i', 'o', 'u'}
    cc = cls_map.get(first, 4)
    vc = 5
    for ch in w:
        if ch in vowels:
            vc = 0
            break
    return {'consonant_class': cc, 'vowel_class': vc, 'stress_code': 0, 'is_oov_p': True}


def compute_p_coordinate(pf: dict, tables: dict) -> np.ndarray:
    p1 = tables['p_consonant'][pf['consonant_class']].copy()
    p2 = tables['p_vowel'][pf['vowel_class']].copy()
    p_raw = np.concatenate([p1, p2])
    p_norm = l2_normalize(p_raw)
    return np.ascontiguousarray((p_norm * BLOCK_WEIGHTS['p']).astype(np.float32))


def compute_r_features(word: str, stemmer: PorterStemmer) -> dict:
    w = word.lower()
    stem = stemmer.stem(w)
    stem_sem = deterministic_hash_int(stem, R_STEM_SEMANTIC_COUNT)
    affix = _classify_affix(w, stem)
    return {'stem': stem, 'stem_semantic_class': stem_sem, 'affix_type': affix}


def _classify_affix(word: str, stem: str) -> int:
    if word == stem:
        return 0
    if word.endswith('s') and stem == word[:-1]:
        return 1
    if word.endswith('ed') and stem == word[:-2]:
        return 2
    if word.endswith('ing') and stem == word[:-3]:
        return 3
    if (word.endswith('er') or word.endswith('or')) and stem == word[:-2]:
        return 4
    if word.endswith('ly') and stem == word[:-2]:
        return 5
    if (word.endswith('tion') or word.endswith('ment')) and stem == word[:-4]:
        return 6
    if word.endswith('s'):
        return 1
    if word.endswith('ed'):
        return 2
    if word.endswith('ing'):
        return 3
    if word.endswith('er') or word.endswith('or'):
        return 4
    if word.endswith('ly'):
        return 5
    if word.endswith('tion') or word.endswith('ment'):
        return 6
    return 7


def compute_r_coordinate(rf: dict, tables: dict) -> np.ndarray:
    r1 = tables['r_stem_semantic'][rf['stem_semantic_class']].copy()
    r2 = tables['r_affix_type'][rf['affix_type']].copy()
    r_raw = np.concatenate([r1, r2])
    r_norm = l2_normalize(r_raw)
    return np.ascontiguousarray((r_norm * BLOCK_WEIGHTS['r']).astype(np.float32))


def compute_s_features(word: str) -> dict:
    w = word.lower()
    synsets = wn.synsets(w)
    noun_synsets = [s for s in synsets if s.pos() == 'n']
    if not noun_synsets:
        l1_id = deterministic_hash_int(w, S_L1_COUNT)
        return {
            'l1_id': l1_id, 'l2_id': 0, 'l3_id': 0, 'l4_id': 0,
            'synset_id': '', 'is_oov_s': True,
            'is_polysemy': len(synsets) > 1,
        }
    synset = noun_synsets[0]
    l1_id = _get_l1_id(synset)
    l2_id = _get_l2_id(synset)
    l3_id = synset.offset()
    l4_id = _get_l4_id(synset, w)
    return {
        'l1_id': l1_id, 'l2_id': l2_id, 'l3_id': l3_id, 'l4_id': l4_id,
        'synset_id': f"{synset.pos()}-{synset.offset():08d}",
        'is_oov_s': False, 'is_polysemy': len(noun_synsets) > 1,
    }


def _get_l1_id(synset) -> int:
    ln = synset.lexname()
    if ln in L1_NAME_TO_ID:
        return L1_NAME_TO_ID[ln]
    return deterministic_hash_int(ln, S_L1_COUNT)


def _get_l2_id(synset) -> int:
    hypers = synset.hypernyms()
    if hypers:
        return hypers[0].offset()
    return 0


def _get_l4_id(synset, word: str) -> int:
    lemmas = synset.lemmas()
    for i, lm in enumerate(lemmas):
        if lm.name().lower() == word.lower():
            return i
    return 0


def build_s_sphere_code_tables(all_sf: list[dict]) -> dict:
    l2_ids = set()
    l3_ids = set()
    l4_by_l3: dict[int, set[int]] = {}
    for sf in all_sf:
        l2_ids.add(sf['l2_id'])
        l3_ids.add(sf['l3_id'])
        l3 = sf['l3_id']
        if l3 not in l4_by_l3:
            l4_by_l3[l3] = set()
        l4_by_l3[l3].add(sf['l4_id'])
    l2_sorted = sorted(l2_ids)
    l3_sorted = sorted(l3_ids)
    l2_id_map = {old: new for new, old in enumerate(l2_sorted)}
    l3_id_map = {old: new for new, old in enumerate(l3_sorted)}
    l2_codes = sphere_code(8, len(l2_sorted))
    l3_codes = sphere_code(6, len(l3_sorted))
    l4_codes: dict[int, np.ndarray] = {}
    l4_id_maps: dict[int, dict[int, int]] = {}
    for l3_old, l4_set in l4_by_l3.items():
        l3_new = l3_id_map[l3_old]
        l4_sorted = sorted(l4_set)
        l4_id_maps[l3_new] = {old: new for new, old in enumerate(l4_sorted)}
        l4_codes[l3_new] = sphere_code(2, len(l4_sorted))
    return {
        'l2_codes': l2_codes, 'l3_codes': l3_codes, 'l4_codes': l4_codes,
        'l2_id_map': l2_id_map, 'l3_id_map': l3_id_map,
        'l4_id_maps': l4_id_maps,
        'l2_count': len(l2_sorted), 'l3_count': len(l3_sorted),
    }


def compute_s_coordinate(sf: dict, st: dict) -> np.ndarray:
    l1_dim = 16
    l1_vec = np.zeros(l1_dim, dtype=np.float32)
    idx = sf['l1_id'] if sf['l1_id'] < l1_dim else deterministic_hash_int(str(sf['l1_id']), l1_dim)
    l1_vec[idx] = 1.0
    l2_new = st['l2_id_map'].get(sf['l2_id'], 0)
    l2_vec = st['l2_codes'][l2_new].copy()
    l3_new = st['l3_id_map'].get(sf['l3_id'], 0)
    l3_vec = st['l3_codes'][l3_new].copy()
    if l3_new in st['l4_codes'] and l3_new in st['l4_id_maps']:
        l4_local = st['l4_id_maps'][l3_new].get(sf['l4_id'], 0)
        l4_vec = st['l4_codes'][l3_new][l4_local].copy()
    else:
        l4_vec = np.zeros(2, dtype=np.float32)
    s_raw = np.concatenate([l1_vec, l2_vec, l3_vec, l4_vec])
    s_norm = l2_normalize(s_raw)
    return np.ascontiguousarray((s_norm * BLOCK_WEIGHTS['s']).astype(np.float32))


def encode_en_id(gf: dict, pf: dict, rf: dict, sf: dict) -> str:
    g = f"{_BASE36[gf['g_2gram_main']]}{_BASE36[gf['g_3gram_main']]}"
    p0 = IF_COMBINE_EN.get((pf['consonant_class'], pf['vowel_class']), '0')
    p = f"{p0}{pf['stress_code']}"
    r = f"{rf['stem_semantic_class']}{rf['affix_type']:02d}"
    s0 = to_base36(sf['l1_id'], 1)
    s1 = to_base36(sf['l2_id'] % (36**2), 2)
    s2 = to_base36(sf['l3_id'] % (36**3), 3)
    s = f"{s0}{s1}{s2}"
    return f"{g}{p}{r}{s}00000000"


def collect_word_list(cmu: dict) -> list[str]:
    words = set()
    for w in cmu.keys():
        wl = w.lower()
        if '_' not in wl and len(wl) <= 30:
            words.add(wl)
    for lemma in wn.all_lemma_names(pos='n'):
        wl = lemma.lower()
        if '_' not in wl and ' ' not in wl and len(wl) <= 30:
            words.add(wl)
    words.add('zero')
    return sorted(words)


def main():
    print("=== 英文数据生成脚本（Phase 2）===")
    print()

    print("[1/8] 加载 CMUdict...")
    cmu = cmudict.dict()
    print(f"  CMUdict词条数: {len(cmu)}")

    print("[2/8] 加载 WordNet 名词...")
    wn_noun_count = len(list(wn.all_lemma_names(pos='n')))
    print(f"  WordNet名词词条数: {wn_noun_count}")

    print("[3/8] 收集单词列表...")
    words = collect_word_list(cmu)
    print(f"  总单词数: {len(words)}")

    print("[4/8] 预生成 G/P/R 段球面码表...")
    tables = precompute_sphere_code_tables()

    print("[5/8] 计算所有单词特征 (G/P/R/S)...")
    stemmer = PorterStemmer()
    all_features = []
    for i, word in enumerate(words):
        gf = compute_g_features(word)
        pf = compute_p_features(word, cmu)
        rf = compute_r_features(word, stemmer)
        sf = compute_s_features(word)
        is_oov = pf.get('is_oov_p', False) and sf.get('is_oov_s', False)
        all_features.append({
            'word': word, 'g': gf, 'p': pf, 'r': rf, 's': sf, 'is_oov': is_oov,
        })
        if (i + 1) % 20000 == 0:
            print(f"  已处理 {i + 1}/{len(words)}")
    print(f"  特征计算完成: {len(all_features)} 个单词")

    print("[6/8] 构建 S 段球面码表...")
    s_tables = build_s_sphere_code_tables([f['s'] for f in all_features])
    print(f"  L2类别数: {s_tables['l2_count']}, L3类别数: {s_tables['l3_count']}")

    print("[7/8] 计算坐标 + ID编码...")
    coords = []
    id_maps = []
    feat_rows = []
    for i, feat in enumerate(all_features):
        w = feat['word']
        gc = compute_g_coordinate(feat['g'], tables)
        pc = compute_p_coordinate(feat['p'], tables)
        rc = compute_r_coordinate(feat['r'], tables)
        sc = compute_s_coordinate(feat['s'], s_tables)
        lc = np.zeros(64, dtype=np.float32)
        cc = np.zeros(64, dtype=np.float32)
        full = np.ascontiguousarray(
            np.concatenate([gc, pc, rc, sc, lc, cc]).astype(np.float32)
        )
        cid = encode_en_id(feat['g'], feat['p'], feat['r'], feat['s'])
        coords.append({
            'word': w, 'coord_s': sc, 'coord_full': full,
            'coord_id': cid, 'is_oov': feat['is_oov'],
        })
        id_maps.append({'word': w, 'coord_id': cid, 'is_oov': feat['is_oov']})
        feat_rows.append({
            'word': w,
            'g_2gram_hash': feat['g']['g_2gram_main'],
            'g_3gram_hash': feat['g']['g_3gram_main'],
            'consonant_class': feat['p']['consonant_class'],
            'vowel_class': feat['p']['vowel_class'],
            'stress_code': feat['p']['stress_code'],
            'stem': feat['r']['stem'],
            'stem_semantic_class': feat['r']['stem_semantic_class'],
            'affix_type': feat['r']['affix_type'],
            'synset_id': feat['s']['synset_id'],
            'l1_id': feat['s']['l1_id'],
            'l2_id': feat['s']['l2_id'],
            'l3_id': feat['s']['l3_id'],
            'l4_id': feat['s']['l4_id'],
            'is_polysemy': feat['s']['is_polysemy'],
            'is_oov': feat['is_oov'],
        })
        if (i + 1) % 20000 == 0:
            print(f"  已处理 {i + 1}/{len(words)}")

    print("  以 'zero' 为原点平移...")
    zero_idx = None
    for i, c in enumerate(coords):
        if c['word'] == 'zero':
            zero_idx = i
            break
    if zero_idx is not None:
        origin = coords[zero_idx]['coord_full'].copy()
        for c in coords:
            c['coord_full'] = np.ascontiguousarray(
                (c['coord_full'] - origin).astype(np.float32)
            )
        print("  原点 'zero' 平移完成")
    else:
        print("  警告: 'zero' 不在列表中，跳过平移")

    print("[8/8] 输出 CSV 文件...")
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..',
        'coordmatch-data', 'src', 'coordmatch_data', 'data', 'en'
    )
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    fp = os.path.join(out_dir, 'en_word_features.csv')
    with open(fp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow([
            'word', 'g_2gram_hash', 'g_3gram_hash',
            'consonant_class', 'vowel_class', 'stress_code',
            'stem', 'stem_semantic_class', 'affix_type',
            'synset_id', 'l1_id', 'l2_id', 'l3_id', 'l4_id',
            'is_polysemy', 'is_oov',
        ])
        for r in feat_rows:
            wr.writerow([
                r['word'], r['g_2gram_hash'], r['g_3gram_hash'],
                r['consonant_class'], r['vowel_class'], r['stress_code'],
                r['stem'], r['stem_semantic_class'], r['affix_type'],
                r['synset_id'], r['l1_id'], r['l2_id'], r['l3_id'], r['l4_id'],
                r['is_polysemy'], r['is_oov'],
            ])
    print(f"  {fp} ({len(feat_rows)} 行)")

    cp = os.path.join(out_dir, 'en_word_coordinate.csv')
    with open(cp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['word', 'coord_s', 'coord_full', 'coord_id', 'is_oov'])
        for c in coords:
            cs = ';'.join(f'{v:.8f}' for v in c['coord_s'])
            cf = ';'.join(f'{v:.8f}' for v in c['coord_full'])
            wr.writerow([c['word'], cs, cf, c['coord_id'], c['is_oov']])
    print(f"  {cp} ({len(coords)} 行)")

    ip = os.path.join(out_dir, 'en_word_id_map.csv')
    with open(ip, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['word', 'coord_id', 'is_oov'])
        for r in id_maps:
            wr.writerow([r['word'], r['coord_id'], r['is_oov']])
    print(f"  {ip} ({len(id_maps)} 行)")

    oov_count = sum(1 for f in all_features if f['is_oov'])
    poly_count = sum(1 for f in all_features if f['s']['is_polysemy'])
    print()
    print("=== 英文数据生成完成 ===")
    print(f"总单词数: {len(words)}")
    print(f"OOV单词数: {oov_count} ({oov_count/len(words)*100:.1f}%)")
    print(f"多义词数: {poly_count} ({poly_count/len(words)*100:.1f}%)")


if __name__ == '__main__':
    main()