"""英文单词级切分器（EnglishTokenizer）。

遵循架构师铁律 T2：标点绝不能变成拥有独立坐标的 token。

切分规则：
  1. 按空格和标点切分
  2. 标点作为分隔符，不作为 token
  3. 缩写词（如 U.S.A.）合并为单个 token
  4. 数字（如 3.14）合并为单个 token
  5. 连字符词（如 state-of-the-art）合并为单个 token

示例：
  "The quick brown fox" → ["The", "quick", "brown", "fox"]
  "state-of-the-art design" → ["state-of-the-art", "design"]
  "U.S.A. is a country" → ["U.S.A.", "is", "a", "country"]
  "3.14 is pi" → ["3.14", "is", "pi"]
"""

from __future__ import annotations
import re

_TOKEN_PATTERN = re.compile(
    r"""
    (?:
        # 缩写词：U.S.A. / e.g. / i.e.
        (?:[A-Za-z]\.){2,}
        | # 数字：3.14 / 1,000
        \d+(?:[.,]\d+)*
        | # 连字符词：state-of-the-art
        [A-Za-z]+(?:-[A-Za-z]+)+
        | # 普通单词
        [A-Za-z]+
        | # 纯数字
        \d+
    )
    """,
    re.VERBOSE,
)


class EnglishTokenizer:
    """英文单词级切分器。

    纯函数实现：输入相同 → 输出相同，无副作用。
    与中文 CharTokenizer 的字级切分对齐：英文每个单词 = 一个坐标点。
    """

    @staticmethod
    def tokenize(text: str, skip_punctuation: bool = True) -> list[str]:
        """将英文文本切分为单词序列。

        Args:
            text: 输入文本
            skip_punctuation: 是否跳过标点（始终为 True，标点不作为 token）

        Returns:
            单词列表（保留顺序）
        """
        if not text:
            return []
        return _TOKEN_PATTERN.findall(text)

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
        return [(m.start(), m.group()) for m in _TOKEN_PATTERN.finditer(text)]