#!/usr/bin/env python
"""日语数据生成脚本（Phase 5 离线预处理）。

遵循架构师铁律 T1：所有 N-gram、WordNet、部首查询
都在此脚本中完成，核心引擎只查表。

生成三个CSV文件：
  - ja_word_features.csv：单词特征表
  - ja_word_coordinate.csv：单词坐标表（192维）
  - ja_word_id_map.csv：单词ID映射表

日语G/P/R/S四段方案：
  G段: 字符类型N-gram哈希（2-gram 1024类 + 3-gram 1024类）
  P段: 假名音素分类（辅音行10类 + 元音段5类）
  R段: 汉字部首SHA256哈希6类 + 假名行段8类
  S段: 日本语WordNet（L1=25类名词顶层, L2/L3/L4=动态）
"""

from __future__ import annotations
import csv
import hashlib
import os
import sys

import numpy as np

import nltk
from nltk.corpus import wordnet as wn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from coordmatch.primitives.sphere_code import sphere_code
from coordmatch.primitives.distance import l2_normalize
from coordmatch.primitives.id_encoder import to_base36

# ── 常量 ──
G_2GRAM_COUNT = 1024
G_3GRAM_COUNT = 1024
P_CONSONANT_COUNT = 7
P_VOWEL_COUNT = 5
R_RADICAL_SEMANTIC_COUNT = 6
R_KANA_ROW_COUNT = 8
S_L1_COUNT = 25

BLOCK_WEIGHTS = {"g": 0.05, "p": 0.05, "r": 0.10, "s": 0.25, "l": 0.0, "c": 0.0}

_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# 假名辅音行分类（7类：あ/か/さ/た/な/は/ま行，や/ら/わ/ん合并到ま行）
# 7类 × 5元音段 = 35 ≤ 36（Base36 1字符容量）
KANA_CONSONANT_ROW = {
    'あ': 0, 'い': 0, 'う': 0, 'え': 0, 'お': 0, 'わ': 0, 'を': 0, 'ん': 0,
    'か': 1, 'き': 1, 'く': 1, 'け': 1, 'こ': 1,
    'さ': 2, 'し': 2, 'す': 2, 'せ': 2, 'そ': 2,
    'た': 3, 'ち': 3, 'つ': 3, 'て': 3, 'と': 3,
    'な': 4, 'に': 4, 'ぬ': 4, 'ね': 4, 'の': 4,
    'は': 5, 'ひ': 5, 'ふ': 5, 'へ': 5, 'ほ': 5,
    'ま': 6, 'み': 6, 'む': 6, 'め': 6, 'も': 6,
    'や': 6, 'ゆ': 6, 'よ': 6,
    'ら': 6, 'り': 6, 'る': 6, 'れ': 6, 'ろ': 6,
}

# 假名元音段分类（あ/い/う/え/お → 0~4）
KANA_VOWEL_COL = {
    'あ': 0, 'か': 0, 'さ': 0, 'た': 0, 'な': 0, 'は': 0, 'ま': 0, 'や': 0, 'ら': 0, 'わ': 0,
    'い': 1, 'き': 1, 'し': 1, 'ち': 1, 'に': 1, 'ひ': 1, 'み': 1, 'り': 1,
    'う': 2, 'く': 2, 'す': 2, 'つ': 2, 'ふ': 2, 'む': 2, 'ゆ': 2, 'る': 2,
    'え': 3, 'け': 3, 'せ': 3, 'て': 3, 'ね': 3, 'へ': 3, 'め': 3, 'れ': 3,
    'お': 4, 'こ': 4, 'そ': 4, 'と': 4, 'の': 4, 'ほ': 4, 'も': 4, 'よ': 4, 'ろ': 4, 'を': 4,
    'ん': 4,
}

# 假名行段分类（用于R段，8类）
KANA_ROW_R = {
    'あ': 0, 'い': 0, 'う': 0, 'え': 0, 'お': 0, 'ん': 0,
    'か': 1, 'き': 1, 'く': 1, 'け': 1, 'こ': 1,
    'さ': 2, 'し': 2, 'す': 2, 'せ': 2, 'そ': 2,
    'た': 3, 'ち': 3, 'つ': 3, 'て': 3, 'と': 3,
    'な': 4, 'に': 4, 'ぬ': 4, 'ね': 4, 'の': 4,
    'は': 5, 'ひ': 5, 'ふ': 5, 'へ': 5, 'ほ': 5,
    'ま': 6, 'み': 6, 'む': 6, 'め': 6, 'も': 6,
    'や': 7, 'ゆ': 7, 'よ': 7, 'ら': 7, 'り': 7, 'る': 7, 'れ': 7, 'ろ': 7, 'わ': 7, 'を': 7,
}

# WordNet名词25个顶层类别（与英文共用）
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

# IF_COMBINE: (consonant_row, vowel_col) → Base36 1字符
IF_COMBINE_JA = {
    (i, j): _BASE36[i * P_VOWEL_COUNT + j]
    for i in range(P_CONSONANT_COUNT)
    for j in range(P_VOWEL_COUNT)
}


def deterministic_hash_int(s: str, mod: int) -> int:
    h = hashlib.sha256(s.encode('utf-8')).hexdigest()
    return int(h[:8], 16) % mod


def _is_kanji(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def _is_hiragana(ch: str) -> bool:
    return 0x3040 <= ord(ch) <= 0x309F


def _is_katakana(ch: str) -> bool:
    return 0x30A0 <= ord(ch) <= 0x30FF


def _katakana_to_hiragana(ch: str) -> str:
    cp = ord(ch)
    if 0x30A1 <= cp <= 0x30F6:
        return chr(cp + (0x3040 - 0x30A0))
    return ch


# ── 球面码表预生成 ──
def precompute_sphere_code_tables():
    tables = {}
    tables['g_2gram'] = sphere_code(4, G_2GRAM_COUNT)
    tables['g_3gram'] = sphere_code(4, G_3GRAM_COUNT)
    tables['p_consonant'] = sphere_code(4, P_CONSONANT_COUNT)
    tables['p_vowel'] = sphere_code(4, P_VOWEL_COUNT)
    tables['r_radical_semantic'] = sphere_code(8, R_RADICAL_SEMANTIC_COUNT)
    tables['r_kana_row'] = sphere_code(8, R_KANA_ROW_COUNT)
    return tables


# ── G段计算 ──
def compute_g_features(word: str) -> dict:
    w = word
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
def compute_p_features(word: str) -> dict:
    hiragana_word = ''.join(_katakana_to_hiragana(ch) for ch in word)

    consonant_row = P_CONSONANT_COUNT - 1
    for ch in hiragana_word:
        if ch in KANA_CONSONANT_ROW:
            consonant_row = KANA_CONSONANT_ROW[ch]
            break

    vowel_col = P_VOWEL_COUNT - 1
    for ch in hiragana_word:
        if ch in KANA_VOWEL_COL:
            vowel_col = KANA_VOWEL_COL[ch]
            break

    has_kana = any(_is_hiragana(ch) or _is_katakana(ch) for ch in word)
    is_oov_p = not has_kana

    return {
        'consonant_row': consonant_row,
        'vowel_col': vowel_col,
        'is_oov_p': is_oov_p,
    }


def compute_p_coordinate(pf: dict, tables: dict) -> np.ndarray:
    p1 = tables['p_consonant'][pf['consonant_row']].copy()
    p2 = tables['p_vowel'][pf['vowel_col']].copy()
    p_raw = np.concatenate([p1, p2])
    p_norm = l2_normalize(p_raw)
    return np.ascontiguousarray((p_norm * BLOCK_WEIGHTS['p']).astype(np.float32))


# ── R段计算 ──
def compute_r_features(word: str) -> dict:
    hiragana_word = ''.join(_katakana_to_hiragana(ch) for ch in word)

    kanji_chars = [ch for ch in word if _is_kanji(ch)]
    if kanji_chars:
        radical_key = ''.join(kanji_chars)
        radical_semantic = deterministic_hash_int(radical_key, R_RADICAL_SEMANTIC_COUNT)
    else:
        radical_semantic = deterministic_hash_int(word, R_RADICAL_SEMANTIC_COUNT)

    kana_chars = [ch for ch in hiragana_word if _is_hiragana(ch)]
    if kana_chars:
        first_kana = kana_chars[0]
        kana_row = KANA_ROW_R.get(first_kana, R_KANA_ROW_COUNT - 1)
    else:
        kana_row = R_KANA_ROW_COUNT - 1

    return {
        'radical_semantic': radical_semantic,
        'kana_row': kana_row,
    }


def compute_r_coordinate(rf: dict, tables: dict) -> np.ndarray:
    r1 = tables['r_radical_semantic'][rf['radical_semantic']].copy()
    r2 = tables['r_kana_row'][rf['kana_row']].copy()
    r_raw = np.concatenate([r1, r2])
    r_norm = l2_normalize(r_raw)
    return np.ascontiguousarray((r_norm * BLOCK_WEIGHTS['r']).astype(np.float32))


# ── S段计算 ──
def compute_s_features(word: str) -> dict:
    synsets = wn.synsets(word, lang='jpn')
    noun_synsets = [s for s in synsets if s.pos() == 'n']

    if not noun_synsets:
        l1_id = deterministic_hash_int(word, S_L1_COUNT)
        return {
            'l1_id': l1_id, 'l2_id': 0, 'l3_id': 0, 'l4_id': 0,
            'synset_id': '', 'is_oov_s': True,
            'is_polysemy': len(synsets) > 1,
        }

    synset = noun_synsets[0]
    l1_id = _get_l1_id(synset)
    l2_id = _get_l2_id(synset)
    l3_id = synset.offset()
    l4_id = _get_l4_id(synset, word)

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
    lemmas = synset.lemmas(lang='jpn')
    for i, lm in enumerate(lemmas):
        if lm.name() == word:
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


# ── ID编码 ──
def encode_ja_id(gf: dict, pf: dict, rf: dict, sf: dict) -> str:
    g = f"{_BASE36[gf['g_2gram_main']]}{_BASE36[gf['g_3gram_main']]}"
    p0 = IF_COMBINE_JA.get((pf['consonant_row'], pf['vowel_col']), '0')
    p = f"{p0}0"
    r = f"{rf['radical_semantic']}{rf['kana_row']:02d}"
    s0 = to_base36(sf['l1_id'], 1)
    s1 = to_base36(sf['l2_id'] % (36**2), 2)
    s2 = to_base36(sf['l3_id'] % (36**3), 3)
    s = f"{s0}{s1}{s2}"
    return f"{g}{p}{r}{s}00000000"


# ── 单词列表收集 ──
def collect_word_list() -> list[str]:
    words = set()
    for lemma in wn.all_lemma_names(lang='jpn'):
        wl = lemma.strip()
        if wl and len(wl) <= 30:
            words.add(wl)
    words.add('零')
    return sorted(words)


# ── 主流程 ──
def main():
    print("=== 日语数据生成脚本（Phase 5）===")
    print()

    print("[1/8] 加载日语 WordNet...")
    ja_lemmas = list(wn.all_lemma_names(lang='jpn'))
    print(f"  日语WordNet词条数: {len(ja_lemmas)}")

    print("[2/8] 收集单词列表...")
    words = collect_word_list()
    print(f"  总单词数: {len(words)}")

    print("[3/8] 预生成 G/P/R 段球面码表...")
    tables = precompute_sphere_code_tables()

    print("[4/8] 计算所有单词特征 (G/P/R/S)...")
    all_features = []
    for i, word in enumerate(words):
        gf = compute_g_features(word)
        pf = compute_p_features(word)
        rf = compute_r_features(word)
        sf = compute_s_features(word)
        is_oov = pf.get('is_oov_p', False) and sf.get('is_oov_s', False)
        all_features.append({
            'word': word, 'g': gf, 'p': pf, 'r': rf, 's': sf, 'is_oov': is_oov,
        })
        if (i + 1) % 20000 == 0:
            print(f"  已处理 {i + 1}/{len(words)}")
    print(f"  特征计算完成: {len(all_features)} 个单词")

    print("[5/8] 构建 S 段球面码表...")
    s_tables = build_s_sphere_code_tables([f['s'] for f in all_features])
    print(f"  L2类别数: {s_tables['l2_count']}, L3类别数: {s_tables['l3_count']}")

    print("[6/8] 计算坐标 + ID编码...")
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
        cid = encode_ja_id(feat['g'], feat['p'], feat['r'], feat['s'])
        coords.append({
            'word': w, 'coord_s': sc, 'coord_full': full,
            'coord_id': cid, 'is_oov': feat['is_oov'],
        })
        id_maps.append({'word': w, 'coord_id': cid, 'is_oov': feat['is_oov']})
        feat_rows.append({
            'word': w,
            'g_2gram_hash': feat['g']['g_2gram_main'],
            'g_3gram_hash': feat['g']['g_3gram_main'],
            'consonant_row': feat['p']['consonant_row'],
            'vowel_col': feat['p']['vowel_col'],
            'radical_semantic': feat['r']['radical_semantic'],
            'kana_row': feat['r']['kana_row'],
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

    print("[7/8] 以 '零' 为原点平移...")
    zero_idx = None
    for i, c in enumerate(coords):
        if c['word'] == '零':
            zero_idx = i
            break
    if zero_idx is not None:
        origin = coords[zero_idx]['coord_full'].copy()
        for c in coords:
            c['coord_full'] = np.ascontiguousarray(
                (c['coord_full'] - origin).astype(np.float32)
            )
        print("  原点 '零' 平移完成")
    else:
        print("  警告: '零' 不在列表中，跳过平移")

    print("[8/8] 输出 CSV 文件...")
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..',
        'coordmatch-data', 'src', 'coordmatch_data', 'data', 'ja'
    )
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    fp = os.path.join(out_dir, 'ja_word_features.csv')
    with open(fp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow([
            'word', 'g_2gram_hash', 'g_3gram_hash',
            'consonant_row', 'vowel_col',
            'radical_semantic', 'kana_row',
            'synset_id', 'l1_id', 'l2_id', 'l3_id', 'l4_id',
            'is_polysemy', 'is_oov',
        ])
        for r in feat_rows:
            wr.writerow([
                r['word'], r['g_2gram_hash'], r['g_3gram_hash'],
                r['consonant_row'], r['vowel_col'],
                r['radical_semantic'], r['kana_row'],
                r['synset_id'], r['l1_id'], r['l2_id'], r['l3_id'], r['l4_id'],
                r['is_polysemy'], r['is_oov'],
            ])
    print(f"  {fp} ({len(feat_rows)} 行)")

    cp = os.path.join(out_dir, 'ja_word_coordinate.csv')
    with open(cp, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['word', 'coord_s', 'coord_full', 'coord_id', 'is_oov'])
        for c in coords:
            cs = ';'.join(f'{v:.8f}' for v in c['coord_s'])
            cf = ';'.join(f'{v:.8f}' for v in c['coord_full'])
            wr.writerow([c['word'], cs, cf, c['coord_id'], c['is_oov']])
    print(f"  {cp} ({len(coords)} 行)")

    ip = os.path.join(out_dir, 'ja_word_id_map.csv')
    with open(ip, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['word', 'coord_id', 'is_oov'])
        for r in id_maps:
            wr.writerow([r['word'], r['coord_id'], r['is_oov']])
    print(f"  {ip} ({len(id_maps)} 行)")

    oov_count = sum(1 for f in all_features if f['is_oov'])
    poly_count = sum(1 for f in all_features if f['s']['is_polysemy'])
    print()
    print("=== 日语数据生成完成 ===")
    print(f"总单词数: {len(words)}")
    print(f"OOV单词数: {oov_count} ({oov_count/len(words)*100:.1f}%)")
    print(f"多义词数: {poly_count} ({poly_count/len(words)*100:.1f}%)")


if __name__ == '__main__':
    main()