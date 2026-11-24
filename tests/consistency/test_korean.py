"""Phase 5 韩语组件单元测试。

覆盖：
  - KoreanTokenizer：音节级切分（Hangul/汉字/拉丁/数字/混合）
  - KoreanNormalizer：全角→半角、NFC、标点跳过、空白折叠
  - KoreanProfile：配置参数正确性
"""

from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "coordmatch-data/src"))

from coordmatch.primitives.tokenizers.ko import KoreanTokenizer
from coordmatch.primitives.normalizer.normalizers.ko import KoreanNormalizer
from coordmatch.languages.ko import KoreanProfile


# ── KoreanTokenizer ──

class TestKoreanTokenizer:

    def test_hangul_only(self):
        assert KoreanTokenizer.tokenize("품질") == ["품", "질"]

    def test_single_syllable(self):
        assert KoreanTokenizer.tokenize("영") == ["영"]

    def test_hangul_long(self):
        tokens = KoreanTokenizer.tokenize("품질보증")
        assert tokens == ["품", "질", "보", "증"]

    def test_mixed_hangul_latin(self):
        tokens = KoreanTokenizer.tokenize("품질standard")
        assert "품" in tokens
        assert "질" in tokens
        assert "standard" in tokens

    def test_mixed_hangul_digit(self):
        tokens = KoreanTokenizer.tokenize("품질3.14")
        assert "품" in tokens
        assert "질" in tokens
        assert "3.14" in tokens

    def test_hanja_each_char(self):
        tokens = KoreanTokenizer.tokenize("品質")
        assert "品" in tokens
        assert "質" in tokens

    def test_punctuation_not_token(self):
        tokens = KoreanTokenizer.tokenize("품질.보증!")
        assert "품" in tokens
        assert "질" in tokens
        assert "보" in tokens
        assert "증" in tokens
        assert "." not in tokens
        assert "!" not in tokens

    def test_empty_string(self):
        assert KoreanTokenizer.tokenize("") == []

    def test_only_punctuation(self):
        assert KoreanTokenizer.tokenize(".!?") == []

    def test_tokenize_with_positions(self):
        result = KoreanTokenizer.tokenize_with_positions("품질보")
        assert len(result) == 3
        assert result[0][1] == "품"
        assert result[1][1] == "질"
        assert result[2][1] == "보"

    def test_deterministic(self):
        text = "품질보증"
        assert KoreanTokenizer.tokenize(text) == KoreanTokenizer.tokenize(text)

    def test_space_separated(self):
        tokens = KoreanTokenizer.tokenize("품질 보증")
        assert tokens == ["품", "질", "보", "증"]


# ── KoreanNormalizer ──

class TestKoreanNormalizer:

    @pytest.fixture
    def normalizer(self):
        return KoreanNormalizer(skip_punctuation=True)

    def test_fullwidth_to_halfwidth(self, normalizer):
        result = normalizer.normalize("ＡＢＣ１２３")
        assert "ABC" in result.text
        assert "123" in result.text

    def test_punctuation_stripped(self, normalizer):
        result = normalizer.normalize("품질.보증!")
        assert "." not in result.text
        assert "!" not in result.text
        assert "품" in result.text
        assert "보" in result.text

    def test_whitespace_folding(self, normalizer):
        result = normalizer.normalize("품질    보증")
        assert result.text == "품질 보증"

    def test_empty_string(self, normalizer):
        result = normalizer.normalize("")
        assert result.text == ""

    def test_only_punctuation(self, normalizer):
        result = normalizer.normalize(".!?")
        assert result.text == ""

    def test_nfc_normalization(self, normalizer):
        result = normalizer.normalize("품질")
        assert "품" in result.text
        assert "질" in result.text

    def test_rules_applied(self, normalizer):
        result = normalizer.normalize("품질")
        assert "K1" in result.rules_applied
        assert "K2" in result.rules_applied
        assert "K3" in result.rules_applied
        assert "K4" in result.rules_applied
        assert "K5" in result.rules_applied

    def test_deterministic(self, normalizer):
        text = "품질보증"
        r1 = normalizer.normalize(text)
        r2 = normalizer.normalize(text)
        assert r1.text == r2.text


# ── KoreanProfile ──

class TestKoreanProfile:

    def test_lang_code(self):
        assert KoreanProfile.lang_code == "ko"

    def test_origin_token(self):
        assert KoreanProfile.origin_token == "영"

    def test_coord_full_dim(self):
        assert KoreanProfile.coord_full_dim == 192

    def test_active_dims(self):
        assert KoreanProfile.active_dims == 64

    def test_id_total_length(self):
        assert KoreanProfile.id_total_length == 21

    def test_block_weights(self):
        bw = KoreanProfile.block_weights
        assert bw["g"] == 0.05
        assert bw["p"] == 0.05
        assert bw["r"] == 0.10
        assert bw["s"] == 0.25

    def test_seg_offsets(self):
        so = KoreanProfile.seg_offsets
        assert so["G"] == (0, 2)
        assert so["P"] == (2, 4)
        assert so["R"] == (4, 7)
        assert so["S"] == (7, 13)

    def test_coord_dims(self):
        cd = KoreanProfile.coord_dims
        assert cd["G"] == 8
        assert cd["P"] == 8
        assert cd["R"] == 16
        assert cd["S"] == 32

    def test_g_segment_config(self):
        g = KoreanProfile.segment("G")
        assert g.dim == 8
        assert g.enabled is True
        assert g.category_counts == {"2gram": 1024, "3gram": 1024}

    def test_p_segment_config(self):
        p = KoreanProfile.segment("P")
        assert p.dim == 8
        assert p.enabled is True
        assert p.category_counts == {"consonant_class": 6, "vowel_class": 6}

    def test_r_segment_config(self):
        r = KoreanProfile.segment("R")
        assert r.dim == 16
        assert r.enabled is True
        assert r.category_counts == {"initial_semantic": 6, "final_class": 8}

    def test_s_segment_config(self):
        s = KoreanProfile.segment("S")
        assert s.dim == 32
        assert s.enabled is True
        assert s.category_counts == {"L1": 25}

    def test_l_segment_disabled(self):
        l = KoreanProfile.segment("L")
        assert l.enabled is False

    def test_c_segment_disabled(self):
        c = KoreanProfile.segment("C")
        assert c.enabled is False

    def test_coord_dims_sum_to_192(self):
        total = sum(KoreanProfile.coord_dims.values())
        assert total == 192

    def test_id_seg_lengths_sum_to_21(self):
        total = sum(KoreanProfile.id_seg_lengths.values())
        assert total == 21

    def test_text_norm_version(self):
        assert KoreanProfile.text_norm_version == "tn-ko-v1.0"