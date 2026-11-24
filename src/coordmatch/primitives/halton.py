"""L1.halton: Halton 序列生成（附录 A2 锁实现）。

约束（附录 A2）：
  - 用 float64 内部运算，最后转 float32
  - 除法/加法的顺序不能变
  - 不得用 numpy 向量化替代标准循环（除非结果 bit-level 一致）

伪代码逐行翻译自附录 A2：
    def halton_sequence(dim, n, bases):
        points = zeros((n, dim))
        for i in range(n):
            for j in range(dim):
                f = 1.0
                r = 0.0
                idx = i + 1  # 从1开始
                while idx > 0:
                    f = f / bases[j]
                    r = r + f * (idx % bases[j])
                    idx = idx // bases[j]
                points[i][j] = r
        return points
"""

from __future__ import annotations
import numpy as np


def halton_sequence(dim: int, n: int, bases: tuple[int, ...] | list[int]) -> np.ndarray:
    """生成 Halton 序列。

    Args:
        dim: 维度
        n: 点数
        bases: 各维度的基数，长度等于 dim

    Returns:
        (n, dim) float64 数组，内部运算全部 float64 标准循环。

    约束:
        - 运算顺序严格按附录 A2，不得向量化
        - float64 内部运算
    """
    if len(bases) != dim:
        raise ValueError(f"bases 长度 {len(bases)} != dim {dim}")
    points = np.zeros((n, dim), dtype=np.float64)
    for i in range(n):
        for j in range(dim):
            f = 1.0
            r = 0.0
            idx = i + 1  # 从 1 开始
            base = bases[j]
            while idx > 0:
                f = f / base
                r = r + f * (idx % base)
                idx = idx // base
            points[i][j] = r
    return points