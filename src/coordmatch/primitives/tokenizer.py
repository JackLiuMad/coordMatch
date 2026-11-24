"""L1.tokenizer: 中文字符切分（参考实现 CharTokenizerReference）。

纯函数、无状态、确定性。将文本切分为单字序列。
与 jieba 分词不同：按字切分，不按词切分。

多语言适配：不同语言的 Tokenizer 是不同的类（如 EnglishTokenizer），
通过 LanguageProfile.tokenizer_cls 切换，而非同一类的不同配置。
"""

from __future__ import annotations
import unicodedata


def is_cjk_char(ch: str) -> bool:
    """判断是否为 CJK 统一表意文字（含扩展区）。"""
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF        # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF     # CJK Unified Ideographs Extension A
        or 0x20000 <= cp <= 0x2A6DF   # CJK Unified Ideographs Extension B
        or 0x2A700 <= cp <= 0x2B73F   # CJK Unified Ideographs Extension C
        or 0x2B740 <= cp <= 0x2B81F   # CJK Unified Ideographs Extension D
        or 0x2B820 <= cp <= 0x2CEAF   # CJK Unified Ideographs Extension E
        or 0xF900 <= cp <= 0xFAFF     # CJK Compatibility Ideographs
    )


def is_meaningful_char(ch: str) -> bool:
    """判断是否为参与坐标化的字符（CJK + 基本拉丁 + 数字）。"""
    if is_cjk_char(ch):
        return True
    cp = ord(ch)
    if 0x0030 <= cp <= 0x0039:   # 0-9
        return True
    if 0x0041 <= cp <= 0x005A:   # A-Z
        return True
    if 0x0061 <= cp <= 0x007A:   # a-z
        return True
    return False


class CharTokenizer:
    """中文字符切分器（CharTokenizerReference）。

    纯函数实现：输入相同 → 输出相同，无副作用。
    所有方法为 @staticmethod，保证向后兼容。
    """

    @staticmethod
    def tokenize(text: str, skip_punctuation: bool = True) -> list[str]:
        """将文本切分为单字序列。

        Args:
            text: 输入文本
            skip_punctuation: 是否跳过标点/空白/控制符

        Returns:
            字符列表（保留顺序）
        """
        if not text:
            return []
        if skip_punctuation:
            return [ch for ch in text if is_meaningful_char(ch)]
        return list(text)

    @staticmethod
    def tokenize_with_positions(
        text: str, skip_punctuation: bool = True,
    ) -> list[tuple[int, str]]:
        """切分并保留原始位置索引。

        Returns:
            [(position, char), ...]
        """
        if not text:
            return []
        if skip_punctuation:
            return [(i, ch) for i, ch in enumerate(text) if is_meaningful_char(ch)]
        return list(enumerate(text))