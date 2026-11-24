"""T4 文本规范化测试（text_normalization_spec.md §3）。

覆盖：全角/标点/组合字符/零宽/BOM/控制符/空白折叠/偏移映射三关系。
R1（繁简）已启用（opencc-python-reimplemented 已安装）。
R3（异体）需 data_dir 提供 variant_map.csv，默认 fixture 不带 data_dir 故降级。
"""

from __future__ import annotations
from pathlib import Path
import pytest
from coordmatch.primitives.normalizer.normalizer import Normalizer, NormalizeResult
from coordmatch.primitives.normalizer.offset_map import OffsetMap, OffsetEntry
from coordmatch_data import get_data_dir


@pytest.fixture
def normalizer():
    return Normalizer(skip_punctuation=True)


@pytest.fixture
def normalizer_keep_punct():
    return Normalizer(skip_punctuation=False)


@pytest.fixture
def normalizer_with_variants():
    return Normalizer(skip_punctuation=True, data_dir=get_data_dir())


# ── R2: 全半角转换 ──────────────────────────────────────────────

class TestFullwidthToHalfwidth:
    def test_fullwidth_digits(self, normalizer):
        r = normalizer.normalize("０１２３４５６７８９")
        assert r.text == "0123456789"

    def test_fullwidth_uppercase(self, normalizer):
        r = normalizer.normalize("ＡＢＣＤＥ")
        assert r.text == "ABCDE"

    def test_fullwidth_lowercase(self, normalizer):
        r = normalizer.normalize("ａｂｃｄｅ")
        assert r.text == "abcde"

    def test_fullwidth_space(self, normalizer):
        r = normalizer.normalize("\u3000")
        assert r.text == " "

    def test_fullwidth_mixed(self, normalizer):
        r = normalizer.normalize("Ａ１ｂ２")
        assert r.text == "A1b2"

    def test_halfwidth_unchanged(self, normalizer):
        r = normalizer.normalize("ABC123")
        assert r.text == "ABC123"

    def test_fullwidth_with_chinese(self, normalizer):
        r = normalizer.normalize("中文Ａ１")
        assert r.text == "中文A1"


# ── R4: 标点跳过 ──────────────────────────────────────────────

class TestPunctuationSkip:
    def test_chinese_punct(self, normalizer):
        r = normalizer.normalize("你好，世界")
        assert r.text == "你好世界"

    def test_english_punct(self, normalizer):
        r = normalizer.normalize("hello, world")
        assert r.text == "hello world"

    def test_mixed_punct(self, normalizer):
        r = normalizer.normalize("中文。English!")
        assert r.text == "中文English"

    def test_keep_punct_mode(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("你好，世界")
        assert r.text == "你好,世界"

    def test_only_punct(self, normalizer):
        r = normalizer.normalize("，。！？")
        assert r.text == ""

    def test_quotes(self, normalizer):
        r = normalizer.normalize('"引用"内容')
        assert r.text == "引用内容"


# ── R5: NFC 规范化 ──────────────────────────────────────────────

class TestNFC:
    def test_nfc_combining(self, normalizer):
        # e + combining accent → é (U+00E9)
        r = normalizer.normalize("e\u0301")
        assert r.text == "é"

    def test_nfc_already_combined(self, normalizer):
        r = normalizer.normalize("é")
        assert r.text == "é"

    def test_nfc_chinese_unchanged(self, normalizer):
        r = normalizer.normalize("中文测试")
        assert r.text == "中文测试"


# ── R6: 零宽/BOM/控制符清除 ───────────────────────────────────

class TestZeroWidthControl:
    def test_bom(self, normalizer):
        r = normalizer.normalize("\uFEFF你好")
        assert r.text == "你好"

    def test_zero_width_space(self, normalizer):
        r = normalizer.normalize("你\u200B好")
        assert r.text == "你好"

    def test_zero_width_joiner(self, normalizer):
        r = normalizer.normalize("你\u200C好")
        assert r.text == "你好"

    def test_control_chars(self, normalizer):
        r = normalizer.normalize("你\x00\x01好")
        assert r.text == "你好"

    def test_del_char(self, normalizer):
        r = normalizer.normalize("你\x7F好")
        assert r.text == "你好"

    def test_multiple_zero_width(self, normalizer):
        r = normalizer.normalize("\uFEFF\u200B你\u200C\u200D好")
        assert r.text == "你好"


# ── R7: 空白折叠 ──────────────────────────────────────────────

class TestWhitespaceFolding:
    def test_multiple_spaces(self, normalizer):
        r = normalizer.normalize("你   好")
        assert r.text == "你 好"

    def test_mixed_whitespace(self, normalizer):
        r = normalizer.normalize("你 \t\n 好")
        assert r.text == "你 好"

    def test_leading_trailing(self, normalizer):
        r = normalizer.normalize("  你好  ")
        assert r.text == " 你好 "

    def test_only_whitespace(self, normalizer):
        r = normalizer.normalize("   ")
        assert r.text == " "

    def test_newline_folding(self, normalizer):
        r = normalizer.normalize("你\n\n\n好")
        assert r.text == "你 好"


# ── 偏移映射三关系 ─────────────────────────────────────────────

class TestOffsetMap:
    def test_1_1_mapping(self, normalizer):
        r = normalizer.normalize("你好")
        assert len(r.offset_map.entries) == 2
        for e in r.offset_map.entries:
            assert e.type == "1-1"

    def test_1_0_mapping_punct(self, normalizer):
        r = normalizer.normalize("你，好")
        skipped = [e for e in r.offset_map.entries if e.type == "1-0"]
        assert len(skipped) == 1
        assert skipped[0].raw_pos == 1

    def test_1_0_mapping_zero_width(self, normalizer):
        r = normalizer.normalize("你\u200B好")
        skipped = [e for e in r.offset_map.entries if e.type == "1-0"]
        assert len(skipped) == 1

    def test_1_0_mapping_whitespace(self, normalizer):
        r = normalizer.normalize("你  好")
        skipped = [e for e in r.offset_map.entries if e.type == "1-0"]
        assert len(skipped) == 1

    def test_raw_to_norm(self, normalizer):
        r = normalizer.normalize("你，好")
        assert r.offset_map.raw_to_norm(0) == 0
        assert r.offset_map.raw_to_norm(1) is None
        assert r.offset_map.raw_to_norm(2) == 1

    def test_norm_to_raw(self, normalizer):
        r = normalizer.normalize("你，好")
        assert r.offset_map.norm_to_raw(0) == 0
        assert r.offset_map.norm_to_raw(1) == 2

    def test_fullwidth_offset(self, normalizer):
        r = normalizer.normalize("ＡＢ")
        assert r.text == "AB"
        for e in r.offset_map.entries:
            assert e.type == "1-1"


# ── 混合场景 ─────────────────────────────────────────────────

class TestMixedScenarios:
    def test_fullwidth_and_punct(self, normalizer):
        r = normalizer.normalize("Ａ，Ｂ")
        assert r.text == "AB"

    def test_zero_width_and_punct(self, normalizer):
        r = normalizer.normalize("你\u200B，好")
        assert r.text == "你好"

    def test_fullwidth_space_and_folding(self, normalizer):
        r = normalizer.normalize("你\u3000\u3000好")
        assert r.text == "你 好"

    def test_complex_mixed(self, normalizer):
        r = normalizer.normalize("\uFEFFＡ１，你\u200B好！")
        assert r.text == "A1你好"

    def test_empty_string(self, normalizer):
        r = normalizer.normalize("")
        assert r.text == ""
        assert len(r.offset_map.entries) == 0

    def test_single_char(self, normalizer):
        r = normalizer.normalize("你")
        assert r.text == "你"

    def test_preserves_raw(self, normalizer):
        raw = "你\u200B，好"
        r = normalizer.normalize(raw)
        assert r.raw_text == raw


# ── 规则降级标记 ─────────────────────────────────────────────

class TestDegradedRules:
    def test_r1_applied(self, normalizer):
        assert "R1" in normalizer.rules_applied

    def test_r3_degraded_without_data_dir(self, normalizer):
        assert "R3" in normalizer.rules_degraded

    def test_r3_applied_with_data_dir(self, normalizer_with_variants):
        assert "R3" in normalizer_with_variants.rules_applied

    def test_r2_applied(self, normalizer):
        assert "R2" in normalizer.rules_applied

    def test_rules_applied_list(self, normalizer):
        assert set(normalizer.rules_applied) == {
            "R1", "R2", "R4", "R5", "R6", "R7",
        }

    def test_rules_applied_with_variants(self, normalizer_with_variants):
        assert set(normalizer_with_variants.rules_applied) == {
            "R1", "R2", "R3", "R4", "R5", "R6", "R7",
        }


# ── R1: 繁简转换 ──────────────────────────────────────────────

class TestTraditionalToSimplified:
    def test_basic_t2s(self, normalizer):
        r = normalizer.normalize("繁體")
        assert r.text == "繁体"

    def test_common_traditional(self, normalizer):
        r = normalizer.normalize("簡體字測試")
        assert r.text == "简体字测试"

    def test_simplified_unchanged(self, normalizer):
        r = normalizer.normalize("简体字")
        assert r.text == "简体字"

    def test_mixed_trad_simp(self, normalizer):
        r = normalizer.normalize("繁體简体")
        assert r.text == "繁体简体"

    def test_traditional_with_punct(self, normalizer):
        r = normalizer.normalize("繁體，中文！")
        assert r.text == "繁体中文"

    def test_traditional_with_fullwidth(self, normalizer):
        r = normalizer.normalize("繁體Ａ１")
        assert r.text == "繁体A1"

    def test_idempotent_t2s(self, normalizer):
        r1 = normalizer.normalize("繁體中文")
        r2 = normalizer.normalize(r1.text)
        assert r1.text == r2.text

    def test_traditional_sentence(self, normalizer):
        r = normalizer.normalize("這是一個繁體中文的句子")
        assert r.text == "这是一个繁体中文的句子"

    def test_traditional_with_zero_width(self, normalizer):
        r = normalizer.normalize("繁\u200B體")
        assert r.text == "繁体"


# ── R3: 异体字映射 ──────────────────────────────────────────────

class TestVariantMap:
    def test_variant_basic(self, normalizer_with_variants):
        r = normalizer_with_variants.normalize("峯")
        assert r.text == "峰"

    def test_variant_in_sentence(self, normalizer_with_variants):
        r = normalizer_with_variants.normalize("高峯")
        assert r.text == "高峰"

    def test_variant_multiple(self, normalizer_with_variants):
        r = normalizer_with_variants.normalize("峯朶")
        assert r.text == "峰朵"

    def test_standard_unchanged(self, normalizer_with_variants):
        r = normalizer_with_variants.normalize("峰")
        assert r.text == "峰"

    def test_variant_with_punct(self, normalizer_with_variants):
        r = normalizer_with_variants.normalize("高峯，低谷")
        assert r.text == "高峰低谷"

    def test_variant_idempotent(self, normalizer_with_variants):
        r1 = normalizer_with_variants.normalize("高峯")
        r2 = normalizer_with_variants.normalize(r1.text)
        assert r1.text == r2.text

    def test_variant_with_traditional(self, normalizer_with_variants):
        r = normalizer_with_variants.normalize("繁體高峯")
        assert r.text == "繁体高峰"

# ── R2 扩展：全角符号 ────────────────────────────────────────────

class TestFullwidthExtended:
    def test_fullwidth_colon(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("：")
        assert r.text == ":"

    def test_fullwidth_semicolon(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("；")
        assert r.text == ";"

    def test_fullwidth_comma(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("，")
        assert r.text == ","

    def test_fullwidth_period(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("．")
        assert r.text == "."

    def test_fullwidth_question(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("？")
        assert r.text == "?"

    def test_fullwidth_exclaim(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("！")
        assert r.text == "!"

    def test_fullwidth_at(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("＠")
        assert r.text == "@"

    def test_fullwidth_plus(self, normalizer):
        r = normalizer.normalize("＋")
        assert r.text == "+"

    def test_fullwidth_minus(self, normalizer_keep_punct):
        r = normalizer_keep_punct.normalize("－")
        assert r.text == "-"

    def test_fullwidth_equal(self, normalizer):
        r = normalizer.normalize("＝")
        assert r.text == "="


# ── R4 扩展：更多标点 ────────────────────────────────────────────

class TestPunctuationExtended:
    def test_chinese_brackets(self, normalizer):
        r = normalizer.normalize("你（好）世")
        assert r.text == "你好世"

    def test_chinese_brackets_book(self, normalizer):
        r = normalizer.normalize("你《好》世")
        assert r.text == "你好世"

    def test_dash(self, normalizer):
        r = normalizer.normalize("你—好")
        assert r.text == "你好"

    def test_ellipsis(self, normalizer):
        r = normalizer.normalize("你…好")
        assert r.text == "你好"

    def test_slash(self, normalizer):
        r = normalizer.normalize("你/好")
        assert r.text == "你好"

    def test_backslash(self, normalizer):
        r = normalizer.normalize("你\\好")
        assert r.text == "你好"

    def test_at_sign(self, normalizer):
        r = normalizer.normalize("你@好")
        assert r.text == "你好"

    def test_hash(self, normalizer):
        r = normalizer.normalize("你#好")
        assert r.text == "你好"

    def test_percent(self, normalizer):
        r = normalizer.normalize("你%好")
        assert r.text == "你好"

    def test_ampersand(self, normalizer):
        r = normalizer.normalize("你&好")
        assert r.text == "你好"


# ── R5 扩展：更多组合字符 ────────────────────────────────────────

class TestNFCExtended:
    def test_nfc_a_grave(self, normalizer):
        r = normalizer.normalize("a\u0300")
        assert r.text == "à"

    def test_nfc_a_circumflex(self, normalizer):
        r = normalizer.normalize("a\u0302")
        assert r.text == "â"

    def test_nfc_a_tilde(self, normalizer):
        r = normalizer.normalize("a\u0303")
        assert r.text == "ã"

    def test_nfc_u_umlaut(self, normalizer):
        r = normalizer.normalize("u\u0308")
        assert r.text == "ü"

    def test_nfc_c_cedilla(self, normalizer):
        r = normalizer.normalize("c\u0327")
        assert r.text == "ç"

    def test_nfc_multiple_combining(self, normalizer):
        r = normalizer.normalize("e\u0301\u0308")
        assert len(r.text) <= 2

    def test_nfc_preserves_chinese(self, normalizer):
        r = normalizer.normalize("你好世界")
        assert r.text == "你好世界"


# ── R6 扩展：更多控制符 ──────────────────────────────────────────

class TestZeroWidthExtended:
    def test_zero_width_non_joiner(self, normalizer):
        r = normalizer.normalize("你\u200D好")
        assert r.text == "你好"

    def test_left_to_right_mark(self, normalizer):
        r = normalizer.normalize("你\u200E好")
        assert r.text == "你好"

    def test_right_to_left_mark(self, normalizer):
        r = normalizer.normalize("你\u200F好")
        assert r.text == "你好"

    def test_word_joiner(self, normalizer):
        r = normalizer.normalize("你\u2060好")
        assert r.text == "你\u2060好"

    def test_bom_at_end(self, normalizer):
        r = normalizer.normalize("你好\uFEFF")
        assert r.text == "你好"

    def test_bom_in_middle(self, normalizer):
        r = normalizer.normalize("你\uFEFF好")
        assert r.text == "你好"

    def test_multiple_bom(self, normalizer):
        r = normalizer.normalize("\uFEFF\uFEFF你好")
        assert r.text == "你好"

    def test_control_bel(self, normalizer):
        r = normalizer.normalize("你\x07好")
        assert r.text == "你好"

    def test_control_bs(self, normalizer):
        r = normalizer.normalize("你\x08好")
        assert r.text == "你好"

    def test_control_vt(self, normalizer):
        r = normalizer.normalize("你\x0B好")
        assert r.text == "你 好"


# ── R7 扩展：更多空白 ────────────────────────────────────────────

class TestWhitespaceExtended:
    def test_tab_folding(self, normalizer):
        r = normalizer.normalize("你\t\t好")
        assert r.text == "你 好"

    def test_carriage_return(self, normalizer):
        r = normalizer.normalize("你\r\r好")
        assert r.text == "你 好"

    def test_form_feed(self, normalizer):
        r = normalizer.normalize("你\f\f好")
        assert r.text == "你 好"

    def test_mixed_all_whitespace(self, normalizer):
        r = normalizer.normalize("你 \t\n\r\f好")
        assert r.text == "你 好"

    def test_fullwidth_space_folding(self, normalizer):
        r = normalizer.normalize("你\u3000\u3000\u3000好")
        assert r.text == "你 好"

    def test_whitespace_only_tabs(self, normalizer):
        r = normalizer.normalize("\t\t\t")
        assert r.text == " "

    def test_whitespace_at_boundaries(self, normalizer):
        r = normalizer.normalize("\t你好\t")
        assert r.text == " 你好 "


# ── 偏移映射扩展 ─────────────────────────────────────────────────

class TestOffsetMapExtended:
    def test_1_1_chinese(self, normalizer):
        r = normalizer.normalize("你好世界")
        assert len(r.offset_map.entries) == 4
        for e in r.offset_map.entries:
            assert e.type == "1-1"

    def test_1_1_ascii(self, normalizer):
        r = normalizer.normalize("abc")
        assert len(r.offset_map.entries) == 3

    def test_multiple_1_0(self, normalizer):
        r = normalizer.normalize("你，。好")
        skipped = [e for e in r.offset_map.entries if e.type == "1-0"]
        assert len(skipped) == 2

    def test_offset_preserves_order(self, normalizer):
        r = normalizer.normalize("你，好")
        raw_positions = [e.raw_pos for e in r.offset_map.entries]
        assert raw_positions == sorted(raw_positions)

    def test_raw_to_norm_none_for_skipped(self, normalizer):
        r = normalizer.normalize("你\u200B，好")
        assert r.offset_map.raw_to_norm(1) is None

    def test_norm_to_raw_after_fullwidth(self, normalizer):
        r = normalizer.normalize("Ａ好")
        assert r.text == "A好"
        assert r.offset_map.norm_to_raw(0) == 0
        assert r.offset_map.norm_to_raw(1) == 1

    def test_offset_count_matches_raw(self, normalizer):
        raw = "你，好"
        r = normalizer.normalize(raw)
        assert len(r.offset_map.entries) == len(raw)

    def test_offset_empty_string(self, normalizer):
        r = normalizer.normalize("")
        assert len(r.offset_map.entries) == 0


# ── 幂等性 ────────────────────────────────────────────────────────

class TestIdempotency:
    def test_idempotent_chinese(self, normalizer):
        r1 = normalizer.normalize("你好世界")
        r2 = normalizer.normalize(r1.text)
        assert r1.text == r2.text

    def test_idempotent_fullwidth(self, normalizer):
        r1 = normalizer.normalize("ＡＢＣ")
        r2 = normalizer.normalize(r1.text)
        assert r1.text == r2.text

    def test_idempotent_mixed(self, normalizer):
        r1 = normalizer.normalize("你\u200B，好")
        r2 = normalizer.normalize(r1.text)
        assert r1.text == r2.text

    def test_idempotent_whitespace(self, normalizer):
        r1 = normalizer.normalize("你   好")
        r2 = normalizer.normalize(r1.text)
        assert r1.text == r2.text

    def test_idempotent_complex(self, normalizer):
        r1 = normalizer.normalize("\uFEFFＡ１，你\u200B好！")
        r2 = normalizer.normalize(r1.text)
        assert r1.text == r2.text


# ── 边界情况 ──────────────────────────────────────────────────────

class TestEdgeCases:
    def test_long_text(self, normalizer):
        text = "你好" * 100
        r = normalizer.normalize(text)
        assert r.text == text

    def test_repeated_punct(self, normalizer):
        r = normalizer.normalize("你，，，好")
        assert r.text == "你好"

    def test_repeated_zero_width(self, normalizer):
        r = normalizer.normalize("你\u200B\u200B\u200B好")
        assert r.text == "你好"

    def test_only_fullwidth(self, normalizer):
        r = normalizer.normalize("ＡＢＣ")
        assert r.text == "ABC"

    def test_only_control(self, normalizer):
        r = normalizer.normalize("\x00\x01\x02")
        assert r.text == ""

    def test_ascii_only(self, normalizer):
        r = normalizer.normalize("hello world 123")
        assert r.text == "hello world 123"

    def test_digits_only(self, normalizer):
        r = normalizer.normalize("1234567890")
        assert r.text == "1234567890"

    def test_mixed_ascii_chinese(self, normalizer):
        r = normalizer.normalize("abc你好123")
        assert r.text == "abc你好123"

    def test_raw_text_preserved(self, normalizer):
        raw = "Ａ\u200B，好"
        r = normalizer.normalize(raw)
        assert r.raw_text == raw

    def test_result_type(self, normalizer):
        r = normalizer.normalize("你好")
        assert isinstance(r, NormalizeResult)