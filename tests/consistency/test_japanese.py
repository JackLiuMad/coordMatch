"""Phase 5 日语组件单元测试。

覆盖：
  - JapaneseTokenizer：词级切分（汉字/平假名/片假名/罗马字/数字/混合）
  - JapaneseNormalizer：片假名→平假名、全角→半角、长音规范化、标点跳过
  - JapaneseProfile：配置参数正确性
"""

from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "coordmatch-data/src"))

from coordmatch.primitives.tokenizers.ja import JapaneseTokenizer
from coordmatch.primitives.normalizer.normalizers.ja import JapaneseNormalizer
from coordmatch.languages.ja import JapaneseProfile


# ── JapaneseTokenizer ──

class TestJapaneseTokenizer:

    def test_kanji_only(self):
        assert JapaneseTokenizer.tokenize("製品品質") == ["製品品質"]

    def test_hiragana_only(self):
        assert JapaneseTokenizer.tokenize("の") == ["の"]

    def test_katakana_only(self):
        assert JapaneseTokenizer.tokenize("カタログ") == ["カタログ"]

    def test_mixed_kanji_hiragana(self):
        tokens = JapaneseTokenizer.tokenize("製品の品質保証")
        assert "製品" in tokens
        assert "の" in tokens
        assert "品質保証" in tokens

    def test_mixed_kanji_latin(self):
        tokens = JapaneseTokenizer.tokenize("品質standard")
        assert "品質" in tokens
        assert "standard" in tokens

    def test_mixed_katakana_digit(self):
        tokens = JapaneseTokenizer.tokenize("カタログ3.14")
        assert "カタログ" in tokens
        assert "3.14" in tokens

    def test_punctuation_not_token(self):
        tokens = JapaneseTokenizer.tokenize("品質。保証！")
        assert "品質" in tokens
        assert "保証" in tokens
        assert "。" not in tokens
        assert "！" not in tokens

    def test_empty_string(self):
        assert JapaneseTokenizer.tokenize("") == []

    def test_only_punctuation(self):
        assert JapaneseTokenizer.tokenize("。！？") == []

    def test_tokenize_with_positions(self):
        result = JapaneseTokenizer.tokenize_with_positions("製品の品質")
        assert len(result) >= 2
        assert result[0][1] == "製品"

    def test_deterministic(self):
        text = "製品の品質保証期間"
        assert JapaneseTokenizer.tokenize(text) == JapaneseTokenizer.tokenize(text)


# ── JapaneseNormalizer ──

class TestJapaneseNormalizer:

    @pytest.fixture
    def normalizer(self):
        return JapaneseNormalizer(skip_punctuation=True)

    def test_katakana_to_hiragana(self, normalizer):
        result = normalizer.normalize("カタログ")
        assert "かたログ".replace("ログ", "ろぐ") in result.text or "かたろぐ" in result.text

    def test_fullwidth_to_halfwidth(self, normalizer):
        result = normalizer.normalize("ＡＢＣ１２３")
        assert "ABC" in result.text
        assert "123" in result.text

    def test_punctuation_stripped(self, normalizer):
        result = normalizer.normalize("品質。保証！")
        assert "。" not in result.text
        assert "！" not in result.text
        assert "品質" in result.text
        assert "保証" in result.text

    def test_whitespace_folding(self, normalizer):
        result = normalizer.normalize("品質    保証")
        assert result.text == "品質 保証"

    def test_empty_string(self, normalizer):
        result = normalizer.normalize("")
        assert result.text == ""

    def test_only_punctuation(self, normalizer):
        result = normalizer.normalize("。！？")
        assert result.text == ""

    def test_combined_rules(self, normalizer):
        result = normalizer.normalize("カタログ。品質！")
        assert "。" not in result.text
        assert "！" not in result.text

    def test_rules_applied(self, normalizer):
        result = normalizer.normalize("テスト")
        assert "J1" in result.rules_applied
        assert "J2" in result.rules_applied
        assert "J5" in result.rules_applied

    def test_deterministic(self, normalizer):
        text = "製品の品質保証"
        r1 = normalizer.normalize(text)
        r2 = normalizer.normalize(text)
        assert r1.text == r2.text


# ── JapaneseProfile ──

class TestJapaneseProfile:

    def test_lang_code(self):
        assert JapaneseProfile.lang_code == "ja"

    def test_origin_token(self):
        assert JapaneseProfile.origin_token == "零"

    def test_coord_full_dim(self):
        assert JapaneseProfile.coord_full_dim == 192

    def test_active_dims(self):
        assert JapaneseProfile.active_dims == 64

    def test_id_total_length(self):
        assert JapaneseProfile.id_total_length == 21

    def test_block_weights(self):
        bw = JapaneseProfile.block_weights
        assert bw["g"] == 0.05
        assert bw["p"] == 0.05
        assert bw["r"] == 0.10
        assert bw["s"] == 0.25

    def test_seg_offsets(self):
        so = JapaneseProfile.seg_offsets
        assert so["G"] == (0, 2)
        assert so["P"] == (2, 4)
        assert so["R"] == (4, 7)
        assert so["S"] == (7, 13)

    def test_coord_dims(self):
        cd = JapaneseProfile.coord_dims
        assert cd["G"] == 8
        assert cd["P"] == 8
        assert cd["R"] == 16
        assert cd["S"] == 32

    def test_g_segment_config(self):
        g = JapaneseProfile.segment("G")
        assert g.dim == 8
        assert g.enabled is True
        assert g.category_counts == {"2gram": 1024, "3gram": 1024}

    def test_p_segment_config(self):
        p = JapaneseProfile.segment("P")
        assert p.dim == 8
        assert p.enabled is True
        assert p.category_counts == {"consonant_row": 7, "vowel_col": 5}

    def test_r_segment_config(self):
        r = JapaneseProfile.segment("R")
        assert r.dim == 16
        assert r.enabled is True
        assert r.category_counts == {"radical_semantic": 6, "kana_row": 8}

    def test_s_segment_config(self):
        s = JapaneseProfile.segment("S")
        assert s.dim == 32
        assert s.enabled is True
        assert s.category_counts == {"L1": 25}

    def test_l_segment_disabled(self):
        l = JapaneseProfile.segment("L")
        assert l.enabled is False

    def test_c_segment_disabled(self):
        c = JapaneseProfile.segment("C")
        assert c.enabled is False

    def test_coord_dims_sum_to_192(self):
        total = sum(JapaneseProfile.coord_dims.values())
        assert total == 192

    def test_id_seg_lengths_sum_to_21(self):
        total = sum(JapaneseProfile.id_seg_lengths.values())
        assert total == 21

    def test_text_norm_version(self):
        assert JapaneseProfile.text_norm_version == "tn-ja-v1.0"