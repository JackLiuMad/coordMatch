"""L1.sphere_code: 球面码生成（锁实现 HaltonBoxMullerReference）。

按附录 A 逐行翻译，确保同一环境 bit-level 一致、跨环境 <1e-6。

附录 A 锁实现项：
  A1: Halton 基数固定。L2 用 [2,3,5,7,11,13,17,19]（前8），L3 用 [2,3,5,7,11,13]（前6）。
      B2 扩维 L3 到 7 维时用 [2,3,5,7,11,13,17]（前7）。
  A2: Halton 序列 float64 内部运算，标准循环，运算顺序固定（见 halton.py）。
  A3: Box-Muller 含奇数维处理；log/sqrt/cos/sin 统一用 math；pi 统一 math.pi。
  A4: 归一化含零向量处理（row_norm < 1e-10 时置 1.0）。
  A5: L4 解析解 θ_i = 2π·i/n，坐标 (cos θ, sin θ)。
  A6: n 值由 semantic_tree_stats.json 确定（T0-1b 产出），写入 space_version。
  A8: numpy 位压缩 ascontiguousarray（球面码返回也用 ascontiguousarray 保证 C-contiguous）。

距离语义（冻结，R8）：
  S 段距离语义是"层级归属相似度"，不是"连续语义距离"。
  偏序（同叶 > 同小类 > 同中类 > 同大类 > 跨大类）成立即可。
  球面码 n 动态等于实际类别数（方案 D）。

不用（R7）：scipy.stats.qmc.Sphere、Fibonacci 球面、Hadamard、Sobol、二进制/格雷码、低维嵌入。
"""

from __future__ import annotations
import math
import numpy as np

from .halton import halton_sequence
from .interfaces import SphereCodeGeneratorInterface

# pi 统一来源（附录 A3/A5）
PI = math.pi

# 附录 A1：Halton 基数固定（前 8 个素数）
_HALTON_BASES = (2, 3, 5, 7, 11, 13, 17, 19)


def box_muller(halton_pts: np.ndarray) -> np.ndarray:
    """Box-Muller 变换（附录 A3 锁实现）。

    约束:
        - log/sqrt/cos/sin 统一用 math（标量）
        - pi 统一用 math.pi
        - 标准循环，不得向量化（保证运算顺序固定）
        - 奇数维最后一维用 sqrt(-2 ln u1) * cos(2π u2)，与偶数维共用 (u1, u2) 公式

    Args:
        halton_pts: (n, dim) float64 Halton 点

    Returns:
        (n, dim) float64 正态化点
    """
    n, dim = halton_pts.shape
    result = np.zeros((n, dim), dtype=np.float64)
    for i in range(n):
        for j in range(0, dim, 2):
            if j + 1 >= dim:
                # 奇数维的最后一维特殊处理
                u1 = max(halton_pts[i][j], 1e-10)
                result[i][j] = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * PI * halton_pts[i][0])
            else:
                u1 = max(halton_pts[i][j], 1e-10)
                u2 = halton_pts[i][j + 1]
                r = math.sqrt(-2.0 * math.log(u1))
                theta = 2.0 * PI * u2
                result[i][j] = r * math.cos(theta)
                result[i][j + 1] = r * math.sin(theta)
    return result


def normalize_to_sphere(norms: np.ndarray) -> np.ndarray:
    """归一化到单位球面（附录 A4 锁实现）。

    含零向量处理：row_norm < 1e-10 时置 1.0（避免除零）。
    """
    row_norms = np.sqrt(np.sum(norms ** 2, axis=1, keepdims=True))
    row_norms = np.where(row_norms < 1e-10, 1.0, row_norms)
    return norms / row_norms


def sphere_code(d: int, n: int) -> np.ndarray:
    """球面码生成（锁实现，5.1.1 实现骨架 + 附录 A）。

    Args:
        d: 维度。d==2 走 L4 解析解（附录 A5）；d>2 走 Halton+Box-Muller+归一化。
        n: 点数（= 实际类别数，方案 D）。

    Returns:
        (n, d) float32 数组，C-contiguous。同一环境重跑 bit-level 一致。

    约束:
        - 不得用 scipy 替代自实现（R7）
        - 不得用 numpy 向量化替代标准循环（除非 bit-level 一致）
        - 返回 float32 + ascontiguousarray（附录 A2/A8）
    """
    if n <= 0:
        return np.zeros((0, d), dtype=np.float32)

    if d == 2:
        # 附录 A5：L4 解析解 θ_i = 2π·i/n，坐标 (cos θ, sin θ)
        # 标准循环 + math，保证 bit-level 一致
        result = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            theta = 2.0 * PI * i / n
            result[i][0] = math.cos(theta)
            result[i][1] = math.sin(theta)
        return np.ascontiguousarray(result, dtype=np.float32)

    # 附录 A1：基数取前 d 个
    if d > len(_HALTON_BASES):
        raise ValueError(f"维度 {d} 超过可用 Halton 基数数 {len(_HALTON_BASES)}")
    bases = tuple(_HALTON_BASES[:d])

    # 附录 A2：Halton 序列（float64 内部，标准循环）
    pts = halton_sequence(d, n, bases)
    # 附录 A3：Box-Muller（float64，标准循环，math 函数）
    norms = box_muller(pts)
    # 附录 A4：归一化到单位球面
    normalized = normalize_to_sphere(norms)
    # 附录 A2/A8：转 float32 + ascontiguousarray
    return np.ascontiguousarray(normalized, dtype=np.float32)


def get_bases(d: int) -> tuple[int, ...]:
    """获取指定维度的 Halton 基数（附录 A1）。"""
    if d > len(_HALTON_BASES):
        raise ValueError(f"维度 {d} 超过可用 Halton 基数数 {len(_HALTON_BASES)}")
    return tuple(_HALTON_BASES[:d])

class HaltonBoxMullerReference(SphereCodeGeneratorInterface):
    """球面码生成参考实现（Halton + Box-Muller + L4 解析解）。

    锁实现：附录 A 逐行翻译，确保同一环境 bit-level 一致、跨环境 <1e-6。
    替换需升 space_version + 重新生成坐标数据。
    """

    def generate(self, d: int, n: int) -> np.ndarray:
        """生成球面码。

        Args:
            d: 维度。d==2 走 L4 解析解（附录 A5）；d>2 走 Halton+Box-Muller+归一化。
            n: 点数（= 实际类别数，方案 D）。

        Returns:
            (n, d) float32 数组，C-contiguous。同一环境重跑 bit-level 一致。
        """
        return sphere_code(d, n)