"""韩语归一化器（KoreanNormalizer）。

遵循架构师铁律 T1：归一化是实时链路的轻量级文本处理。

归一化规则（与中文 R1-R7 / 英文 E1-E7 / 日语 J1-J7 对齐）：
  K1: 全角→半角（罗马字/数字）
  K2: NFC 规范化（处理 Hangul 组合/分解形式）
  K3: 标点跳过
  K4: 零宽/BOM/控制符清除
  K5: 空白折叠
"""

from __future__ import annotations
import unicodedata

from ...interfaces import NormalizerInterface, NormalizeResult
from ..offset_map import OffsetMap, OffsetEntry


_ZERO_WIDTH_CHARS = frozenset([0xFEFF, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F])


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


class KoreanNormalizer(NormalizerInterface):
    """韩语文本归一化器。

    规范化顺序：K2(NFC) → K1(全角→半角) → K4(清除) → K3(标点跳过) → K5(空白折叠)
    """

    def __init__(self, skip_punctuation: bool = True):
        self.skip_punctuation = skip_punctuation
        self.rules_applied = ["K1", "K2", "K3", "K4", "K5"]
        self.rules_degraded: list[str] = []

    def normalize(self, text: str) -> NormalizeResult:
        rules = list(self.rules_applied)

        # K2: NFC 规范化（处理 Hangul 组合/分解形式）
        nfc_text = unicodedata.normalize("NFC", text)

        # K1: 全角→半角（罗马字和数字）
        half_width = unicodedata.normalize("NFKC", nfc_text)

        # 逐字符处理 K4/K3/K5，构建偏移映射
        result_chars: list[str] = []
        offset_entries: list[OffsetEntry] = []
        norm_pos = 0
        prev_was_space = False

        for raw_idx, ch in enumerate(half_width):
            # K4: 零宽/BOM/控制符清除
            if _is_control_or_zero_width(ord(ch)):
                offset_entries.append(OffsetEntry(
                    norm_pos=None, raw_pos=raw_idx, type="1-0",
                ))
                continue

            # K5: 空白折叠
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

            # K3: 标点跳过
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