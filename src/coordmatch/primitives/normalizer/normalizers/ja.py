"""日语归一化器（JapaneseNormalizer）。

遵循架构师铁律 T1：归一化是实时链路的轻量级文本处理，
不涉及 WordNet/部首查询等重计算。

归一化规则（与中文 R1-R7 / 英文 E1-E7 对齐）：
  J1: 全角→半角（罗马字/数字）
  J2: 片假名→平假名（统一假名表示）
  J3: 长音符号规范化（ー → 前一个元音）
  J4: 标点跳过
  J5: NFC 规范化
  J6: 零宽/BOM/控制符清除
  J7: 空白折叠
"""

from __future__ import annotations
import unicodedata

from ...interfaces import NormalizerInterface, NormalizeResult
from ..offset_map import OffsetMap, OffsetEntry


_ZERO_WIDTH_CHARS = frozenset([0xFEFF, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F])

_KATAKANA_TO_HIRAGANA_OFFSET = 0x3040 - 0x30A0

_LONG_VOWEL_MAP = {
    'a': 'あ', 'i': 'い', 'u': 'う', 'e': 'え', 'o': 'お',
    'あ': 'あ', 'い': 'い', 'う': 'う', 'え': 'え', 'お': 'お',
    'か': 'あ', 'き': 'い', 'く': 'う', 'け': 'え', 'こ': 'お',
    'さ': 'あ', 'し': 'い', 'す': 'う', 'せ': 'え', 'そ': 'お',
    'た': 'あ', 'ち': 'い', 'つ': 'う', 'て': 'え', 'と': 'お',
    'な': 'あ', 'に': 'い', 'ぬ': 'う', 'ね': 'え', 'の': 'お',
    'は': 'あ', 'ひ': 'い', 'ふ': 'う', 'へ': 'え', 'ほ': 'お',
    'ま': 'あ', 'み': 'い', 'む': 'う', 'め': 'え', 'も': 'お',
    'や': 'あ', 'ゆ': 'う', 'よ': 'お',
    'ら': 'あ', 'り': 'い', 'る': 'う', 'れ': 'え', 'ろ': 'お',
    'わ': 'あ', 'を': 'お',
    'ん': 'ん',
    'ア': 'あ', 'イ': 'い', 'ウ': 'う', 'エ': 'え', 'オ': 'お',
    'カ': 'あ', 'キ': 'い', 'ク': 'う', 'ケ': 'え', 'コ': 'お',
    'サ': 'あ', 'シ': 'い', 'ス': 'う', 'セ': 'え', 'ソ': 'お',
    'タ': 'あ', 'チ': 'い', 'ツ': 'う', 'テ': 'え', 'ト': 'お',
    'ナ': 'あ', 'ニ': 'い', 'ヌ': 'う', 'ネ': 'え', 'ノ': 'お',
    'ハ': 'あ', 'ヒ': 'い', 'フ': 'う', 'ヘ': 'え', 'ホ': 'お',
    'マ': 'あ', 'ミ': 'い', 'ム': 'う', 'メ': 'え', 'モ': 'お',
    'ヤ': 'あ', 'ユ': 'う', 'ヨ': 'お',
    'ラ': 'あ', 'リ': 'い', 'ル': 'う', 'レ': 'え', 'ロ': 'お',
    'ワ': 'あ', 'ヲ': 'お',
    'ン': 'ん',
}


def _is_control_or_zero_width(cp: int) -> bool:
    if cp in _ZERO_WIDTH_CHARS:
        return True
    if cp <= 0x1F and cp not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D):
        return True
    if cp == 0x7F:
        return True
    return False


def _is_punctuation(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _is_whitespace(ch: str) -> bool:
    return ch in " \t\n\r\f\v" or unicodedata.category(ch) == "Zs"


def _katakana_to_hiragana(ch: str) -> str:
    cp = ord(ch)
    if 0x30A1 <= cp <= 0x30F6:
        return chr(cp + _KATAKANA_TO_HIRAGANA_OFFSET)
    return ch


def _normalize_long_vowels(text: str) -> str:
    result = []
    for i, ch in enumerate(text):
        if ch == 'ー' and result:
            prev = result[-1]
            replacement = _LONG_VOWEL_MAP.get(prev, prev)
            result.append(replacement)
        else:
            result.append(ch)
    return ''.join(result)


class JapaneseNormalizer(NormalizerInterface):
    """日语文本归一化器。

    规范化顺序：J5(NFC) → J1(全角→半角) → J2(片假名→平假名)
                → J3(长音规范化) → J6(清除) → J4(标点跳过) → J7(空白折叠)
    """

    def __init__(self, skip_punctuation: bool = True):
        self.skip_punctuation = skip_punctuation
        self.rules_applied = ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
        self.rules_degraded: list[str] = []

    def normalize(self, text: str) -> NormalizeResult:
        rules = list(self.rules_applied)

        # J5: NFC 规范化
        nfc_text = unicodedata.normalize("NFC", text)

        # J1: 全角→半角（罗马字和数字）
        half_width = unicodedata.normalize("NFKC", nfc_text)

        # J2: 片假名→平假名
        hiragana_text = ''.join(_katakana_to_hiragana(ch) for ch in half_width)

        # J3: 长音符号规范化（ー → 前一个元音对应的平假名）
        long_vowel_fixed = _normalize_long_vowels(hiragana_text)

        # 逐字符处理 J6/J4/J7，构建偏移映射
        result_chars: list[str] = []
        offset_entries: list[OffsetEntry] = []
        norm_pos = 0
        prev_was_space = False

        for raw_idx, ch in enumerate(long_vowel_fixed):
            # J6: 零宽/BOM/控制符清除
            if _is_control_or_zero_width(ord(ch)):
                offset_entries.append(OffsetEntry(
                    norm_pos=None, raw_pos=raw_idx, type="1-0",
                ))
                continue

            # J7: 空白折叠
            if _is_whitespace(ch):
                if prev_was_space:
                    offset_entries.append(OffsetEntry(
                        norm_pos=None, raw_pos=raw_idx, type="1-0",
                    ))
                    continue
                else:
                    ch = " "
                    prev_was_space = True
            else:
                prev_was_space = False

            # J4: 标点跳过
            if self.skip_punctuation and _is_punctuation(ch):
                offset_entries.append(OffsetEntry(
                    norm_pos=None, raw_pos=raw_idx, type="1-0",
                ))
                continue

            result_chars.append(ch)
            offset_entries.append(OffsetEntry(
                norm_pos=norm_pos, raw_pos=raw_idx, type="1-1",
            ))
            norm_pos += 1

        normalized_text = "".join(result_chars).strip()
        while "  " in normalized_text:
            normalized_text = normalized_text.replace("  ", " ")
        offset_map = OffsetMap(offset_entries)

        return NormalizeResult(
            text=normalized_text,
            offset_map=offset_map,
            raw_text=text,
            rules_applied=rules,
            rules_degraded=list(self.rules_degraded),
        )