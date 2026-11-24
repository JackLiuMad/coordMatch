"""英文归一化器（EnglishNormalizer）。

遵循架构师铁律 T1：所有预处理在离线脚本中完成，实时链路只查表。
但归一化是实时链路的必要步骤（小写化、缩写展开等），属于轻量级文本处理，
不涉及 N-gram/CMUdict/WordNet 等重计算。

归一化规则（与中文 R1-R7 对齐）：
  E1: 小写化（The → the）
  E2: 常见拼写纠错（recieve → receive）
  E3: 缩写展开（don't → do not, can't → cannot）
  E4: 标点跳过（与中文 R4 相同）
  E5: NFC 规范化（与中文 R5 相同）
  E6: 零宽/BOM/控制符清除（与中文 R6 相同）
  E7: 空白折叠（与中文 R7 相同）
"""

from __future__ import annotations
import unicodedata

from ...interfaces import NormalizerInterface, NormalizeResult
from ..offset_map import OffsetMap, OffsetEntry


_ZERO_WIDTH_CHARS = frozenset([0xFEFF, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F])

_SPELLING_FIXES: dict[str, str] = {
    "recieve": "receive", "recieved": "received", "recieving": "receiving",
    "seperate": "separate", "seperated": "separated", "seperately": "separately",
    "definately": "definitely", "occured": "occurred", "occuring": "occurring",
    "untill": "until", "wich": "which", "thier": "their", "freind": "friend",
    "beleive": "believe", "beleived": "believed", "beleiving": "believing",
    "accomodate": "accommodate", "neccessary": "necessary", "tommorow": "tomorrow",
    "wierd": "weird", "alot": "a lot", "thru": "through", "tho": "though",
    "enuf": "enough", "lite": "light", "nite": "night", "rly": "really",
    "b4": "before", "2morrow": "tomorrow", "gr8": "great", "w8": "wait",
    "plz": "please", "thx": "thanks", "sry": "sorry", "np": "no problem",
    "btw": "by the way", "fyi": "for your information", "imo": "in my opinion",
    "imho": "in my humble opinion", "lol": "laugh out loud", "brb": "be right back",
    "afk": "away from keyboard", "idk": "i do not know", "tbh": "to be honest",
    "smh": "shaking my head", "ngl": "not going to lie", "rn": "right now",
    "u": "you", "ur": "your", "r": "are", "n": "and", "b": "be",
}

_ABBREVIATIONS: dict[str, str] = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
    "couldn't": "could not", "can't": "cannot", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "it's": "it is", "he's": "he is", "she's": "she is", "that's": "that is",
    "there's": "there is", "here's": "here is", "what's": "what is",
    "who's": "who is", "where's": "where is", "when's": "when is",
    "i'm": "i am", "you're": "you are", "we're": "we are", "they're": "they are",
    "i've": "i have", "you've": "you have", "we've": "we have", "they've": "they have",
    "i'll": "i will", "you'll": "you will", "he'll": "he will", "she'll": "she will",
    "we'll": "we will", "they'll": "they will", "it'll": "it will",
    "i'd": "i would", "you'd": "you would", "he'd": "he would", "she'd": "she would",
    "we'd": "we would", "they'd": "they would", "that'd": "that would",
    "let's": "let us", "y'all": "you all", "gonna": "going to",
    "wanna": "want to", "gotta": "got to", "dunno": "do not know",
    "kinda": "kind of", "sorta": "sort of", "lemme": "let me",
    "gimme": "give me", "outta": "out of", "could've": "could have",
    "should've": "should have", "would've": "would have", "might've": "might have",
    "must've": "must have", "ain't": "is not",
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


class EnglishNormalizer(NormalizerInterface):
    """英文文本归一化器。

    规范化顺序：E5(NFC) → E1(小写) → E3(缩写展开) → E2(拼写纠错)
                → E6(清除) → E4(标点跳过) → E7(空白折叠)
    """

    def __init__(self, skip_punctuation: bool = True):
        self.skip_punctuation = skip_punctuation
        self.rules_applied = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
        self.rules_degraded: list[str] = []

    def normalize(self, text: str) -> NormalizeResult:
        rules = list(self.rules_applied)

        # E5: NFC 规范化
        nfc_text = unicodedata.normalize("NFC", text)

        # E1: 小写化
        lowered = nfc_text.lower()

        # E3: 缩写展开（对整个文本做替换）
        expanded = lowered
        for abbr, full in _ABBREVIATIONS.items():
            expanded = expanded.replace(abbr, full)

        # E2: 拼写纠错（逐词替换）
        words = expanded.split()
        fixed_words = [_SPELLING_FIXES.get(w, w) for w in words]
        fixed_text = " ".join(fixed_words)

        # 逐字符处理 E6/E4/E7，构建偏移映射
        result_chars: list[str] = []
        offset_entries: list[OffsetEntry] = []
        norm_pos = 0
        prev_was_space = False

        for raw_idx, ch in enumerate(fixed_text):
            # E6: 零宽/BOM/控制符清除
            if _is_control_or_zero_width(ord(ch)):
                offset_entries.append(OffsetEntry(
                    norm_pos=None, raw_pos=raw_idx, type="1-0",
                ))
                continue

            # E7: 空白折叠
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

            # E4: 标点跳过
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
        # 空白折叠后处理：连续空格合并为单个空格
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