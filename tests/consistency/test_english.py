"""Phase 3 英文组件单元测试。

覆盖：
  - EnglishTokenizer：单词级切分（基本词、连字符、缩写、数字、标点、空文本、位置）
  - EnglishNormalizer：小写化、缩写展开、拼写纠错、标点跳过、空白折叠
  - EnglishProfile：配置参数正确性、与设计文档一致性
"""

from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "coordmatch-data/src"))

from coordmatch.primitives.tokenizers.en import EnglishTokenizer
from coordmatch.primitives.normalizer.normalizers.en import EnglishNormalizer
from coordmatch.languages.en import EnglishProfile


# ── EnglishTokenizer ──

class TestEnglishTokenizer:

    def test_basic_sentence(self):
        assert EnglishTokenizer.tokenize("The quick brown fox") == ["The", "quick", "brown", "fox"]

    def test_hyphenated_word(self):
        assert EnglishTokenizer.tokenize("state-of-the-art design") == ["state-of-the-art", "design"]

    def test_abbreviation_with_dots(self):
        tokens = EnglishTokenizer.tokenize("U.S.A. is a country")
        assert "U.S.A." in tokens
        assert "is" in tokens
        assert "country" in tokens

    def test_decimal_number(self):
        tokens = EnglishTokenizer.tokenize("3.14 is pi")
        assert "3.14" in tokens
        assert "pi" in tokens

    def test_punctuation_not_token(self):
        tokens = EnglishTokenizer.tokenize("hello, world!")
        assert tokens == ["hello", "world"]

    def test_empty_string(self):
        assert EnglishTokenizer.tokenize("") == []

    def test_only_punctuation(self):
        assert EnglishTokenizer.tokenize("!!! ... ???") == []

    def test_tokenize_with_positions(self):
        result = EnglishTokenizer.tokenize_with_positions("hello world")
        assert result == [(0, "hello"), (6, "world")]

    def test_mixed_alphanumeric(self):
        tokens = EnglishTokenizer.tokenize("version 2.0 release")
        assert "version" in tokens
        assert "2.0" in tokens
        assert "release" in tokens

    def test_newline_as_separator(self):
        tokens = EnglishTokenizer.tokenize("first line\nsecond line")
        assert "first" in tokens
        assert "second" in tokens

    def test_deterministic(self):
        text = "The quick brown fox jumps over the lazy dog"
        assert EnglishTokenizer.tokenize(text) == EnglishTokenizer.tokenize(text)


# ── EnglishNormalizer ──

class TestEnglishNormalizer:

    @pytest.fixture
    def normalizer(self):
        return EnglishNormalizer(skip_punctuation=True)

    def test_lowercase(self, normalizer):
        result = normalizer.normalize("The QUICK Brown")
        assert result.text == "the quick brown"

    def test_apostrophe_expansion(self, normalizer):
        result = normalizer.normalize("don't go")
        assert "do not" in result.text
        assert "go" in result.text

    def test_spelling_correction(self, normalizer):
        result = normalizer.normalize("recieve seperate")
        assert "receive" in result.text
        assert "separate" in result.text

    def test_punctuation_stripped(self, normalizer):
        result = normalizer.normalize("hello, world!")
        assert result.text == "hello world"

    def test_whitespace_folding(self, normalizer):
        result = normalizer.normalize("hello    world")
        assert result.text == "hello world"

    def test_combined_rules(self, normalizer):
        result = normalizer.normalize("Don't recieve this!")
        assert "do not" in result.text
        assert "receive" in result.text

    def test_multiple_abbreviations(self, normalizer):
        result = normalizer.normalize("can't won't shouldn't")
        assert "cannot" in result.text
        assert "will not" in result.text
        assert "should not" in result.text

    def test_empty_string(self, normalizer):
        result = normalizer.normalize("")
        assert result.text == ""

    def test_only_punctuation(self, normalizer):
        result = normalizer.normalize("!!! ... ???")
        assert result.text == ""

    def test_preserves_alphanumeric(self, normalizer):
        result = normalizer.normalize("version 2.0")
        assert "version" in result.text
        assert "2" in result.text
        assert "0" in result.text

    def test_offset_map_basic(self, normalizer):
        result = normalizer.normalize("hello")
        assert result.offset_map.norm_to_raw(0) == 0

    def test_offset_map_punctuation(self, normalizer):
        result = normalizer.normalize("hello, world")
        # "hello" maps to norm_pos 0-4, comma is skipped, "world" maps to norm_pos 6-10
        assert result.offset_map.raw_to_norm(5) is None  # comma skipped

    def test_rules_applied(self, normalizer):
        result = normalizer.normalize("test")
        assert "E1" in result.rules_applied
        assert "E5" in result.rules_applied

    def test_deterministic(self, normalizer):
        text = "Don't recieve this!"
        r1 = normalizer.normalize(text)
        r2 = normalizer.normalize(text)
        assert r1.text == r2.text


# ── EnglishProfile ──

class TestEnglishProfile:

    def test_lang_code(self):
        assert EnglishProfile.lang_code == "en"

    def test_origin_token(self):
        assert EnglishProfile.origin_token == "zero"

    def test_coord_full_dim(self):
        assert EnglishProfile.coord_full_dim == 192

    def test_active_dims(self):
        assert EnglishProfile.active_dims == 64

    def test_id_total_length(self):
        assert EnglishProfile.id_total_length == 21

    def test_block_weights(self):
        bw = EnglishProfile.block_weights
        assert bw["g"] == 0.05
        assert bw["p"] == 0.05
        assert bw["r"] == 0.10
        assert bw["s"] == 0.25
        assert bw["l"] == 0.0
        assert bw["c"] == 0.0

    def test_seg_offsets(self):
        so = EnglishProfile.seg_offsets
        assert so["G"] == (0, 2)
        assert so["P"] == (2, 4)
        assert so["R"] == (4, 7)
        assert so["S"] == (7, 13)
        assert so["L"] == (13, 17)
        assert so["C"] == (17, 21)

    def test_coord_dims(self):
        cd = EnglishProfile.coord_dims
        assert cd["G"] == 8
        assert cd["P"] == 8
        assert cd["R"] == 16
        assert cd["S"] == 32
        assert cd["L"] == 64
        assert cd["C"] == 64

    def test_g_segment_config(self):
        g = EnglishProfile.segment("G")
        assert g.dim == 8
        assert g.block_weight == 0.05
        assert g.enabled is True
        assert g.category_counts == {"2gram": 1024, "3gram": 1024}

    def test_p_segment_config(self):
        p = EnglishProfile.segment("P")
        assert p.dim == 8
        assert p.block_weight == 0.05
        assert p.enabled is True
        assert p.category_counts == {"consonant": 6, "vowel": 6}

    def test_r_segment_config(self):
        r = EnglishProfile.segment("R")
        assert r.dim == 16
        assert r.block_weight == 0.10
        assert r.enabled is True
        assert r.category_counts == {"stem_semantic": 6, "affix_type": 8}

    def test_s_segment_config(self):
        s = EnglishProfile.segment("S")
        assert s.dim == 32
        assert s.block_weight == 0.25
        assert s.enabled is True
        assert s.category_counts == {"L1": 25}

    def test_l_segment_disabled(self):
        l = EnglishProfile.segment("L")
        assert l.enabled is False
        assert l.block_weight == 0.0

    def test_c_segment_disabled(self):
        c = EnglishProfile.segment("C")
        assert c.enabled is False
        assert c.block_weight == 0.0

    def test_s_sub_dims(self):
        sd = EnglishProfile.s_sub_dims
        assert sd["L1"] == 16
        assert sd["L2"] == 8
        assert sd["L3"] == 6
        assert sd["L4"] == 2

    def test_text_norm_version(self):
        assert EnglishProfile.text_norm_version == "tn-en-v1.0"

    def test_coord_dims_sum_to_192(self):
        total = sum(EnglishProfile.coord_dims.values())
        assert total == 192

    def test_id_seg_lengths_sum_to_21(self):
        total = sum(EnglishProfile.id_seg_lengths.values())
        assert total == 21