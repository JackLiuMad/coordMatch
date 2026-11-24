"""日语切分器（JapaneseTokenizer）。

遵循架构师铁律 T2：标点绝不能变成拥有独立坐标的 token。

切分策略：基于字符类型边界的规则分词（无需 MeCab 等外部依赖）。
日语文本由汉字、平假名、片假名、罗马字、数字、标点混合组成，
按字符类型连续性切分为词序列。

字符类型：
  - kanji（汉字）：U+4E00~U+9FFF
  - hiragana（平假名）：U+3040~U+309F
  - katakana（片假名）：U+30A0~U+30FF
  - latin（罗马字）：A-Z, a-z
  - digit（数字）：0-9
  - 其他（标点、符号等）：跳过

切分规则：
  连续相同字符类型的字符组成一个 token。
  标点和符号不作为 token。
  空格作为分隔符。

示例：
  "製品の品質保証" → ["製品", "の", "品質保証"]
  "品質standard" → ["品質", "standard"]
  "カタログ3.14" → ["カタログ", "3.14"]
"""

from __future__ import annotations
import re
import unicodedata


def _char_type(ch: str) -> str:
    cp = ord(ch)
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return "kanji"
    if 0x3040 <= cp <= 0x309F:
        return "hiragana"
    if 0x30A0 <= cp <= 0x30FF:
        return "katakana"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isascii() and ch.isdigit():
        return "digit"
    return "other"


_TOKEN_RE = re.compile(
    r"""
    [\u4E00-\u9FFF\u3400-\u4DBF]+        # 汉字
    | [\u3040-\u309F]+                     # 平假名
    | [\u30A0-\u30FF]+                     # 片假名
    | [A-Za-z]+(?:[-'][A-Za-z]+)*          # 罗马字（含连字符）
    | \d+(?:[.,]\d+)*                      # 数字
    """,
    re.VERBOSE,
)


class JapaneseTokenizer:
    """日语词级切分器。

    纯函数实现：输入相同 → 输出相同，无副作用。
    与中文 CharTokenizer 的字级切分、英文 EnglishTokenizer 的单词级切分对齐：
    日语每个词 = 一个坐标点。
    """

    @staticmethod
    def tokenize(text: str, skip_punctuation: bool = True) -> list[str]:
        """将日语文本切分为词序列。

        Args:
            text: 输入文本
            skip_punctuation: 是否跳过标点（始终为 True）

        Returns:
            词列表（保留顺序）
        """
        if not text:
            return []
        return _TOKEN_RE.findall(text)

    @staticmethod
    def tokenize_with_positions(
        text: str, skip_punctuation: bool = True,
    ) -> list[tuple[int, str]]:
        """切分并保留原始位置索引。

        Returns:
            [(position, word), ...]
        """
        if not text:
            return []
        return [(m.start(), m.group()) for m in _TOKEN_RE.finditer(text)]