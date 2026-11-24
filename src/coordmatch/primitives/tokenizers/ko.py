"""韩语切分器（KoreanTokenizer）。

遵循架构师铁律 T2：标点绝不能变成拥有独立坐标的 token。

切分策略：音节级切分（与中文字级切分对齐）。
韩语 Hangul 音节（가-힣）每个音节 = 一个 token。
汉字（Hanja）每个字 = 一个 token。
拉丁字母连续序列 = 一个 token。
数字连续序列（含小数点）= 一个 token。
标点和符号不作为 token。

字符类型：
  - hangul（韩语音节）：U+AC00~U+D7A3
  - hanja（汉字）：U+4E00~U+9FFF, U+3400~U+4DBF
  - latin（拉丁字母）：A-Z, a-z
  - digit（数字）：0-9
  - 其他（标点、符号等）：跳过

示例：
  "품질보증" → ["품", "질", "보", "증"]
  "quality 품질" → ["quality", "품", "질"]
  "품질3.14" → ["품", "질", "3.14"]
"""

from __future__ import annotations
import re


_TOKEN_RE = re.compile(
    r"""
    [\uAC00-\uD7A3]                       # 韩语音节（逐个切分）
    | [\u4E00-\u9FFF\u3400-\u4DBF]        # 汉字（逐个切分）
    | [A-Za-z]+(?:[-'][A-Za-z]+)*         # 拉丁字母（含连字符）
    | \d+(?:[.,]\d+)*                     # 数字
    """,
    re.VERBOSE,
)


class KoreanTokenizer:
    """韩语音节级切分器。

    纯函数实现：输入相同 → 输出相同，无副作用。
    与中文 CharTokenizer 的字级切分对齐：
    韩语每个音节 = 一个坐标点。
    """

    @staticmethod
    def tokenize(text: str, skip_punctuation: bool = True) -> list[str]:
        """将韩语文本切分为音节序列。

        Args:
            text: 输入文本
            skip_punctuation: 是否跳过标点（始终为 True）

        Returns:
            音节/词列表（保留顺序）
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
            [(position, token), ...]
        """
        if not text:
            return []
        return [(m.start(), m.group()) for m in _TOKEN_RE.finditer(text)]