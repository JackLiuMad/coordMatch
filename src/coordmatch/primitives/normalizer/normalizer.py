"""L1.normalize.normalizer: 文本规范化器（T4）。

规范化规则（text_normalization_spec.md §1，tn-v1.0）：
  R1: 繁简转换（条件加载 opencc，不可用则降级）
  R2: 全半角转换（U+FF01-FF5E → U+0021-005E，U+3000 → U+0020）
  R3: 异体字映射（条件加载 variant_map.csv，无数据则降级）
  R4: 标点跳过（可配开关，unicodedata.category 以 P 开头）
  R5: NFC 规范化（unicodedata.normalize('NFC', ...)）
  R6: 零宽/BOM/控制符清除（U+FEFF, U+200B-200F, U+0000-001F, U+007F）
  R7: 空白折叠（连续空白 → 单空格）

偏移映射（text_normalization_spec.md §2）：
  三关系：1-1（普通）、N-1（合并）、1-0（跳过）
"""

from __future__ import annotations
import csv
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .offset_map import OffsetMap, OffsetEntry
from ..interfaces import NormalizerInterface, NormalizeResult
from ...core.language_profile import LanguageProfile
from ...core.zh_profile import ChineseProfile


# R6: 需要清除的字符码点集合
_ZERO_WIDTH_CHARS = frozenset(
    [0xFEFF, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F]
)


def _is_control_or_zero_width(cp: int) -> bool:
    """R6: 判断是否控制符/零宽/BOM（排除空白字符 \t\n\r\f\v，由 R7 处理）。"""
    if cp in _ZERO_WIDTH_CHARS:
        return True
    if cp <= 0x1F and cp not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D):
        return True
    if cp == 0x7F:
        return True
    return False


def _fullwidth_to_halfwidth(ch: str) -> str:
    """R2: 全角字符转半角。

    U+FF01-FF5E → U+0021-005E
    U+3000 → U+0020
    """
    cp = ord(ch)
    if 0xFF01 <= cp <= 0xFF5E:
        return chr(cp - 0xFEE0)
    if cp == 0x3000:
        return " "
    return ch


def _is_punctuation(ch: str) -> bool:
    """R4: 判断是否标点字符（unicodedata.category 以 P 开头）。"""
    cat = unicodedata.category(ch)
    return cat.startswith("P")


def _is_whitespace(ch: str) -> bool:
    """R7: 判断是否空白字符。"""
    return ch in " \t\n\r\f\v" or unicodedata.category(ch) == "Zs"


def _try_load_opencc():
    """尝试加载 opencc 繁简转换器，返回 (converter, True) 或 (None, False)。"""
    try:
        from opencc import OpenCC
        return OpenCC("t2s"), True
    except Exception:
        return None, False


def _try_load_variant_map(data_dir: Path | None) -> tuple[dict[str, str], bool]:
    """尝试加载异体字映射表，返回 (map, True) 或 ({}, False)。"""
    if data_dir is None:
        return {}, False
    path = data_dir / "variant_map.csv"
    if not path.exists():
        return {}, False
    try:
        vm: dict[str, str] = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("variant") and row.get("standard"):
                    vm[row["variant"]] = row["standard"]
        return vm, len(vm) > 0
    except Exception:
        return {}, False



class OpenCCNormalizerReference(NormalizerInterface):
    """文本规范化器（tn-v1.0，参考实现）。

    规范化顺序：R5(NFC) → R1(繁简) → R3(异体) → R2(全半角) → R6(清除) → R4(标点) → R7(空白)

    R1/R3 条件加载：opencc 可用则启用 R1，variant_map.csv 存在则启用 R3。
    """

    def __init__(
        self,
        skip_punctuation: bool = True,
        data_dir: Path | None = None,
        profile: LanguageProfile | None = None,
    ):
        self.profile = profile or ChineseProfile
        self.skip_punctuation = skip_punctuation
        self.rules_applied = ["R2", "R4", "R5", "R6", "R7"]
        self.rules_degraded: list[str] = []

        self._opencc, r1_ok = _try_load_opencc()
        if r1_ok:
            self.rules_applied.append("R1")
        else:
            self.rules_degraded.append("R1")

        self._variant_map, r3_ok = _try_load_variant_map(data_dir)
        if r3_ok:
            self.rules_applied.append("R3")
        else:
            self.rules_degraded.append("R3")

    def _apply_r1(self, ch: str) -> str:
        """R1: 繁简转换（单字）。"""
        if self._opencc is None:
            return ch
        return self._opencc.convert(ch)

    def _apply_r3(self, ch: str) -> str:
        """R3: 异体字映射（单字）。"""
        return self._variant_map.get(ch, ch)

    def normalize(self, text: str) -> NormalizeResult:
        """规范化文本，返回规范化结果 + 偏移映射。"""
        rules = list(self.rules_applied)

        # R5: NFC 规范化
        nfc_text = unicodedata.normalize("NFC", text)

        # 构建 NFC 偏移映射（NFC 可能改变字符数，但大多数情况下是 1-1）
        # 简化处理：假设 NFC 是 1-1（对于常见中文文本成立）
        nfc_map: list[tuple[int, int]] = []
        if len(nfc_text) == len(text):
            nfc_map = [(i, i) for i in range(len(nfc_text))]
        else:
            # NFC 改变了字符数，用简化映射（可能不精确）
            nfc_map = [(i, i) for i in range(min(len(nfc_text), len(text)))]

        # 逐字符处理 R1/R3/R2/R6/R4/R7
        result_chars: list[str] = []
        offset_entries: list[OffsetEntry] = []
        norm_pos = 0
        prev_was_space = False

        for nfc_idx, ch in enumerate(nfc_text):
            raw_idx = nfc_map[nfc_idx][1] if nfc_idx < len(nfc_map) else nfc_idx

            # R1: 繁简转换（1-1）
            ch = self._apply_r1(ch)

            # R3: 异体字映射（1-1）
            ch = self._apply_r3(ch)

            # R2: 全半角转换
            ch = _fullwidth_to_halfwidth(ch)

            # R6: 零宽/BOM/控制符清除 → 1-0
            if _is_control_or_zero_width(ord(ch)):
                offset_entries.append(OffsetEntry(
                    norm_pos=None, raw_pos=raw_idx, type="1-0",
                ))
                continue

            # R7: 空白折叠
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

            # R4: 标点跳过 → 1-0
            if self.skip_punctuation and _is_punctuation(ch):
                offset_entries.append(OffsetEntry(
                    norm_pos=None, raw_pos=raw_idx, type="1-0",
                ))
                continue

            # 保留字符 → 1-1
            result_chars.append(ch)
            offset_entries.append(OffsetEntry(
                norm_pos=norm_pos, raw_pos=raw_idx, type="1-1",
            ))
            norm_pos += 1

        normalized_text = "".join(result_chars)
        offset_map = OffsetMap(offset_entries)

        return NormalizeResult(
            text=normalized_text,
            offset_map=offset_map,
            raw_text=text,
            rules_applied=rules,
            rules_degraded=list(self.rules_degraded),
        )

Normalizer = OpenCCNormalizerReference