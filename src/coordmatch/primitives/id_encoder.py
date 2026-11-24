"""L1.id_encoder: 六段式 ID 拼接（参考实现 DefaultIdEncoderReference）。

ID 格式（id_spec.md §1，情形 B，T0-1b 冻结）：
  G(2) + P(2) + R(3) + S(6) + L(4) + C(4) = 21 字符

S 段 Base36 编码（id_spec.md §3）：
  S[0:1]  = L1 大类（1 字符 Base36，容量 36 ≥ 12）
  S[1:3]  = L2 中类（2 字符 Base36，容量 1296 ≥ 95）
  S[3:6]  = L3 小类（3 字符 Base36，容量 46656 ≥ 1425）
  L4 不进 ID。

G/P/R 段：M1b 阶段无外部数据，用 "0" 占位。
  后续数据到位后，在此模块扩展 encode_g_segment/encode_p_segment/encode_r_segment。
"""

from __future__ import annotations

from ..core.contract import (
    SEG_OFFSETS, ID_TOTAL_LENGTH, S_SEGMENT_CHARS,
    IF_COMBINE, CharFeatures,
)
from ..core.language_profile import LanguageProfile
from ..core.zh_profile import ChineseProfile

_BASE36_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def to_base36(n: int, width: int) -> str:
    """将非负整数编码为固定宽度 Base36 字符串。

    Base36: 0-9 → '0'-'9', 10-35 → 'A'-'Z'

    Args:
        n: 非负整数
        width: 输出字符串宽度（左填充零）

    Returns:
        固定宽度 Base36 字符串

    Raises:
        ValueError: n < 0 或 n 超出 width 能表示的范围
    """
    if n < 0:
        raise ValueError(f"n 不能为负: {n}")
    max_val = 36 ** width - 1
    if n > max_val:
        raise ValueError(f"n={n} 超出 {width} 字符 Base36 容量 {max_val}")

    chars = []
    for _ in range(width):
        chars.append(_BASE36_CHARS[n % 36])
        n //= 36
    return "".join(reversed(chars))


def from_base36(s: str) -> int:
    """将 Base36 字符串解码为非负整数。"""
    return int(s, 36)


class IdEncoder:
    """六段式 ID 编码器（DefaultIdEncoderReference）。

    所有方法为纯函数（无状态），保证确定性。

    Args:
        profile: 语言Profile（可选，默认ChineseProfile）。
    """

    def __init__(self, profile: LanguageProfile | None = None):
        self.profile = profile or ChineseProfile

    @staticmethod
    def encode_s_segment(l1_id: int, l2_id: int, l3_id: int) -> str:
        """S 段 Base36 编码（6 字符）。

        S = L1(1 char) + L2(2 chars) + L3(3 chars)

        Trie 前缀匹配语义：
          S 前 1 字符相同 = 同大类（L1）
          S 前 3 字符相同 = 同中类（L1+L2）
          S 全 6 字符相同 = 同小类（L1+L2+L3）
        """
        s1 = to_base36(l1_id, 1)
        s2 = to_base36(l2_id, 2)
        s3 = to_base36(l3_id, 3)
        return s1 + s2 + s3

    @staticmethod
    def encode_g_segment(structure_type_code: str, stroke_bucket: str) -> str:
        """G 段编码（2 字符）。

        M1b 占位："00"（无笔画/结构数据）。
        """
        return f"{structure_type_code}{stroke_bucket}"

    @staticmethod
    def encode_p_segment(
        initial_class: int, final_class: int, tone_code: str,
    ) -> str:
        """P 段编码（2 字符）。

        P[0] = IF_COMBINE(initial_class, final_class) → Base36 1 字符
        P[1] = tone_code（1-5）
        """
        if_combine = IF_COMBINE.get((initial_class, final_class), "0")
        return f"{if_combine}{tone_code}"

    @staticmethod
    def encode_r_segment(
        radical_semantic_code: str, radical_id_bucket: int,
    ) -> str:
        """R 段编码（3 字符）。

        M1b 占位："000"（无部首数据）。
        """
        return f"{radical_semantic_code}{radical_id_bucket:02d}"

    @staticmethod
    def encode_id(features: CharFeatures) -> str:
        """完整 ID 生成（21 字符）。

        ID = G(2) + P(2) + R(3) + S(6) + L(4) + C(4)

        L/C 段路径1 固定占位 "0000"。
        """
        g = IdEncoder.encode_g_segment(
            features.structure_type_code, features.stroke_bucket,
        )
        p = IdEncoder.encode_p_segment(
            features.initial_class, features.final_class, features.tone_code,
        )
        r = IdEncoder.encode_r_segment(
            features.radical_semantic_code, features.radical_id_bucket,
        )
        s = IdEncoder.encode_s_segment(features.l1_id, features.l2_id, features.l3_id)
        l = "0000"
        c = "0000"
        return f"{g}{p}{r}{s}{l}{c}"

    @staticmethod
    def encode_uncovered_id() -> str:
        """未覆盖字 ID（id_spec.md §6）。

        所有段填 "??" 占位: G(2)+P(2)+R(3)+S(6)+L(4)+C(4) = 21。
        """
        return "??" + "??" + "???" + "??????" + "????" + "????"

    @staticmethod
    def extract_segment(coord_id: str, seg_name: str) -> str:
        """从 ID 中提取指定段（用 SEG_OFFSETS）。"""
        start, end = SEG_OFFSETS[seg_name]
        return coord_id[start:end]

    @staticmethod
    def extract_s_prefix(coord_id: str, level: int = 3) -> str:
        """提取 S 段前缀用于 Trie 召回。

        Args:
            coord_id: 21 字符 ID
            level: 1=L1 大类(1字符), 2=L1+L2 中类(3字符), 3=L1+L2+L3 小类(6字符)
        """
        s = IdEncoder.extract_segment(coord_id, "S")
        if level == 1:
            return s[:1]
        elif level == 2:
            return s[:3]
        else:
            return s[:6]

    @staticmethod
    def validate_id(coord_id: str) -> bool:
        """校验 ID 格式是否合法。"""
        if len(coord_id) != ID_TOTAL_LENGTH:
            return False
        s = IdEncoder.extract_segment(coord_id, "S")
        if len(s) != S_SEGMENT_CHARS:
            return False
        for ch in s:
            if ch not in _BASE36_CHARS:
                return False
        return True