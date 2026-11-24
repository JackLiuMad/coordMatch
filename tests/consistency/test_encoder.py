"""T2/T3 一致性测试：S 段坐标 + ID 生成。

验收:
  - S 段坐标维度正确（32 = 16+8+6+2）
  - S 段坐标 L2 归一化后乘权重（norm ≈ 0.25）
  - ID 总长 21 字符
  - S 段 Base36 编码正确
  - 同 L1/L2/L3 的字 S 段前缀相同
  - 重跑一致率 100%（bit-level）
  - Tokenizer 确定性
"""

from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from coordmatch.primitives.encoder import FeatureEncoder
from coordmatch.primitives.id_encoder import IdEncoder, to_base36, from_base36
from coordmatch.primitives.tokenizer import CharTokenizer, is_cjk_char
from coordmatch.core.contract import (
    SEG_OFFSETS, ID_TOTAL_LENGTH, S_SEGMENT_CHARS,
    COORD_DIMS, COORD_FULL_DIM, S_SUB_DIMS,
    DEFAULT_BLOCK_WEIGHTS,
)
from coordmatch_data import get_data_dir

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = get_data_dir()


@pytest.fixture(scope="module")
def semantic_tree():
    with open(DATA_DIR / "semantic_tree.json", "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def char_map():
    rows = []
    with open(DATA_DIR / "char_semantic_map.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "char": row["char"],
                "l1_id": int(row["l1_id"]),
                "l2_id": int(row["l2_id"]),
                "l3_id": int(row["l3_id"]),
                "l4_id": int(row["l4_id"]),
            })
    return rows


@pytest.fixture(scope="module")
def encoder(semantic_tree):
    return FeatureEncoder(semantic_tree)


# ── Base36 编码测试 ──────────────────────────────────────────────

class TestBase36:
    def test_zero(self):
        assert to_base36(0, 1) == "0"
        assert to_base36(0, 3) == "000"

    def test_known_values(self):
        assert to_base36(10, 1) == "A"
        assert to_base36(35, 1) == "Z"
        assert to_base36(36, 2) == "10"
        assert to_base36(95, 2) == "2N"
        assert to_base36(1424, 3) == "13K"

    def test_roundtrip(self):
        for n in [0, 1, 11, 35, 36, 95, 1295, 1424, 46655]:
            s = to_base36(n, 6)
            assert from_base36(s) == n

    def test_overflow(self):
        with pytest.raises(ValueError):
            to_base36(36, 1)
        with pytest.raises(ValueError):
            to_base36(-1, 1)


# ── S 段坐标测试 ─────────────────────────────────────────────────

class TestSCoordinate:
    def test_s_dim_is_32(self, encoder, char_map):
        row = char_map[0]
        coord = encoder.encode_s_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
        )
        assert coord.shape == (32,)
        assert coord.dtype == np.float32

    def test_s_norm_is_weighted(self, encoder, char_map):
        w = DEFAULT_BLOCK_WEIGHTS["s"]
        for row in char_map[:100]:
            coord = encoder.encode_s_coordinate(
                row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
            )
            norm = np.sqrt(np.sum(coord ** 2))
            assert abs(norm - w) < 1e-5, f"norm={norm}, expected={w}"

    def test_same_l1_same_prefix_coord(self, encoder, char_map):
        from collections import defaultdict
        by_l1 = defaultdict(list)
        for row in char_map:
            by_l1[row["l1_id"]].append(row)
        for l1, rows in by_l1.items():
            if len(rows) < 2:
                continue
            coords = [
                encoder.encode_s_coordinate(r["l1_id"], r["l2_id"], r["l3_id"], r["l4_id"])
                for r in rows[:2]
            ]
            assert np.allclose(coords[0][:16], coords[1][:16])

    def test_bit_level_reproducibility(self, encoder, char_map):
        row = char_map[0]
        c1 = encoder.encode_s_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
        )
        c2 = encoder.encode_s_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
        )
        assert c1.tobytes() == c2.tobytes()


# ── 全坐标测试 ───────────────────────────────────────────────────

class TestFullCoordinate:
    def test_full_dim_is_192(self, encoder, char_map):
        row = char_map[0]
        coord = encoder.encode_full_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
        )
        assert coord.shape == (192,)
        assert coord.dtype == np.float32

    def test_grl_segments_with_gr_params(self, encoder, char_map):
        row = char_map[0]
        coord_default = encoder.encode_full_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
            initial_idx=1, final_idx=1,
        )
        coord_with_gr = encoder.encode_full_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
            initial_idx=1, final_idx=1,
            structure_type_idx=3, stroke_bucket_idx=2,
            radical_semantic_idx=4, radical_id_idx=100,
        )
        g_end = COORD_DIMS["G"]
        p_end = g_end + COORD_DIMS["P"]
        r_end = p_end + COORD_DIMS["R"]
        assert not np.allclose(coord_with_gr[:g_end], 0.0)
        assert not np.allclose(coord_with_gr[g_end:p_end], 0.0)
        assert not np.allclose(coord_with_gr[p_end:r_end], 0.0)
        assert not np.allclose(coord_default[:g_end], coord_with_gr[:g_end])
        assert not np.allclose(coord_default[p_end:r_end], coord_with_gr[p_end:r_end])

    def test_origin_translation(self, encoder, char_map):
        from collections import defaultdict
        char_to_ids = {r["char"]: (r["l1_id"], r["l2_id"], r["l3_id"], r["l4_id"]) for r in char_map}
        origin = encoder.get_origin_coordinate(char_to_ids, "零")
        row = char_map[0]
        coord_raw = encoder.encode_full_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
        )
        coord_translated = encoder.encode_full_coordinate(
            row["l1_id"], row["l2_id"], row["l3_id"], row["l4_id"],
            origin_coord=origin,
        )
        assert np.allclose(coord_translated, coord_raw - origin)


# ── ID 生成测试 ──────────────────────────────────────────────────

class TestIdEncoder:
    def test_s_segment_length(self, encoder, char_map):
        for row in char_map[:100]:
            s = IdEncoder.encode_s_segment(
                row["l1_id"], row["l2_id"], row["l3_id"],
            )
            assert len(s) == S_SEGMENT_CHARS

    def test_s_segment_base36(self, encoder, char_map):
        valid_chars = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        for row in char_map[:100]:
            s = IdEncoder.encode_s_segment(
                row["l1_id"], row["l2_id"], row["l3_id"],
            )
            for ch in s:
                assert ch in valid_chars

    def test_same_l1_same_s_prefix1(self, char_map):
        from collections import defaultdict
        by_l1 = defaultdict(list)
        for row in char_map:
            s = IdEncoder.encode_s_segment(row["l1_id"], row["l2_id"], row["l3_id"])
            by_l1[row["l1_id"]].append(s)
        for l1, ss in by_l1.items():
            if len(ss) < 2:
                continue
            prefix = ss[0][:1]
            for s in ss:
                assert s[:1] == prefix

    def test_same_l2_same_s_prefix3(self, char_map):
        from collections import defaultdict
        by_l2 = defaultdict(list)
        for row in char_map:
            s = IdEncoder.encode_s_segment(row["l1_id"], row["l2_id"], row["l3_id"])
            by_l2[(row["l1_id"], row["l2_id"])].append(s)
        for key, ss in by_l2.items():
            if len(ss) < 2:
                continue
            prefix = ss[0][:3]
            for s in ss:
                assert s[:3] == prefix

    def test_same_l3_same_s_full(self, char_map):
        from collections import defaultdict
        by_l3 = defaultdict(list)
        for row in char_map:
            s = IdEncoder.encode_s_segment(row["l1_id"], row["l2_id"], row["l3_id"])
            by_l3[row["l3_id"]].append(s)
        for l3, ss in by_l3.items():
            if len(ss) < 2:
                continue
            full = ss[0]
            for s in ss:
                assert s == full

    def test_full_id_length(self, char_map):
        from coordmatch.core.contract import CharFeatures
        row = char_map[0]
        feat = CharFeatures(
            char=row["char"], structure_type_code="0", stroke_bucket="0",
            initial_class=0, final_class=0, tone_code="0",
            primary_initial="", primary_final="", primary_tone="0",
            radical_semantic_code="0", radical_id_bucket=0,
            semantic_path_code="000000",
            l1_id=row["l1_id"], l2_id=row["l2_id"],
            l3_id=row["l3_id"], l4_id=row["l4_id"],
            word_class="", is_polysemy=False, is_uncovered=False,
            source_hash="test",
        )
        coord_id = IdEncoder.encode_id(feat)
        assert len(coord_id) == ID_TOTAL_LENGTH

    def test_segment_extraction(self, char_map):
        from coordmatch.core.contract import CharFeatures
        row = char_map[0]
        feat = CharFeatures(
            char=row["char"], structure_type_code="A", stroke_bucket="B",
            initial_class=2, final_class=3, tone_code="3",
            primary_initial="", primary_final="", primary_tone="3",
            radical_semantic_code="E", radical_id_bucket=5,
            semantic_path_code="000000",
            l1_id=row["l1_id"], l2_id=row["l2_id"],
            l3_id=row["l3_id"], l4_id=row["l4_id"],
            word_class="", is_polysemy=False, is_uncovered=False,
            source_hash="test",
        )
        coord_id = IdEncoder.encode_id(feat)
        assert IdEncoder.extract_segment(coord_id, "G") == "AB"
        assert IdEncoder.extract_segment(coord_id, "S") != ""
        assert len(IdEncoder.extract_segment(coord_id, "S")) == S_SEGMENT_CHARS
        assert IdEncoder.extract_segment(coord_id, "L") == "0000"
        assert IdEncoder.extract_segment(coord_id, "C") == "0000"

    def test_uncovered_id(self):
        uid = IdEncoder.encode_uncovered_id()
        assert len(uid) == ID_TOTAL_LENGTH


# ── Tokenizer 测试 ───────────────────────────────────────────────

class TestTokenizer:
    def test_chinese(self):
        assert CharTokenizer.tokenize("你好世界") == ["你", "好", "世", "界"]

    def test_mixed(self):
        result = CharTokenizer.tokenize("你好A1世界")
        assert result == ["你", "好", "A", "1", "世", "界"]

    def test_skip_punctuation(self):
        result = CharTokenizer.tokenize("你好，世界！", skip_punctuation=True)
        assert result == ["你", "好", "世", "界"]

    def test_keep_punctuation(self):
        result = CharTokenizer.tokenize("你好，世界", skip_punctuation=False)
        assert result == ["你", "好", "，", "世", "界"]

    def test_empty(self):
        assert CharTokenizer.tokenize("") == []

    def test_with_positions(self):
        result = CharTokenizer.tokenize_with_positions("你好，世界")
        assert result == [(0, "你"), (1, "好"), (3, "世"), (4, "界")]

    def test_cjk_detection(self):
        assert is_cjk_char("中") == True
        assert is_cjk_char("A") == False
        assert is_cjk_char("1") == False

    def test_determinism(self):
        text = "这是一段测试文本"
        r1 = CharTokenizer.tokenize(text)
        r2 = CharTokenizer.tokenize(text)
        assert r1 == r2