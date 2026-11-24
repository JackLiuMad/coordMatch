"""一致性测试: 球面码锁实现的 bit-level 一致性（CI 门禁）。

按框架 v1.2 第 4.3.1 节，参考实现必须通过一致性测试。
本测试验证 R6（同一环境重跑 bit-level 一致）。
"""

from __future__ import annotations
import numpy as np
import pytest

from coordmatch.primitives.sphere_code import sphere_code, get_bases, box_muller, normalize_to_sphere
from coordmatch.primitives.halton import halton_sequence


class TestHaltonSequence:
    """附录 A2: Halton 序列。"""

    def test_bit_level_consistent(self):
        """同一环境重跑 bit-level 一致。"""
        a = halton_sequence(3, 50, (2, 3, 5))
        b = halton_sequence(3, 50, (2, 3, 5))
        assert np.array_equal(a, b)

    def test_float64_internal(self):
        """内部运算 float64。"""
        pts = halton_sequence(2, 10, (2, 3))
        assert pts.dtype == np.float64

    def test_range_in_unit(self):
        """Halton 序列值在 [0, 1)。"""
        pts = halton_sequence(4, 100, (2, 3, 5, 7))
        assert pts.min() >= 0.0
        assert pts.max() < 1.0

    def test_first_point(self):
        """i=0 时 idx=1，r = 1/base。"""
        pts = halton_sequence(1, 1, (2,))
        assert pts[0][0] == pytest.approx(0.5)


class TestBoxMuller:
    """附录 A3: Box-Muller。"""

    def test_bit_level_consistent(self):
        halton = halton_sequence(6, 20, (2, 3, 5, 7, 11, 13))
        a = box_muller(halton)
        b = box_muller(halton)
        assert np.array_equal(a, b)

    def test_odd_dim(self):
        """奇数维（B2 扩维 L3 到 7 维）最后一维处理。"""
        halton = halton_sequence(7, 10, (2, 3, 5, 7, 11, 13, 17))
        result = box_muller(halton)
        assert result.shape == (10, 7)
        assert not np.any(np.isnan(result))


class TestNormalizeToSphere:
    """附录 A4: 归一化。"""

    def test_unit_norm(self):
        pts = np.array([[3.0, 4.0], [1.0, 1.0]])
        normalized = normalize_to_sphere(pts)
        norms = np.sqrt(np.sum(normalized ** 2, axis=1))
        assert np.allclose(norms, 1.0)

    def test_zero_vector(self):
        """零向量不除零。"""
        pts = np.array([[0.0, 0.0], [1.0, 1.0]])
        normalized = normalize_to_sphere(pts)
        assert np.allclose(normalized[0], [0.0, 0.0])


class TestSphereCode:
    """球面码锁实现（5.1.1 + 附录 A）。"""

    @pytest.mark.parametrize("d,n", [(2, 20), (6, 100), (8, 256), (6, 1500)])
    def test_bit_level_consistent(self, d, n):
        """R6: 同一环境重跑 bit-level 一致。"""
        a = sphere_code(d, n)
        b = sphere_code(d, n)
        assert np.array_equal(a, b), f"d={d}, n={n} bit-level 不一致"

    @pytest.mark.parametrize("d,n", [(2, 20), (6, 100), (8, 256)])
    def test_float32_output(self, d, n):
        """附录 A2: 返回 float32。"""
        pts = sphere_code(d, n)
        assert pts.dtype == np.float32

    @pytest.mark.parametrize("d,n", [(2, 20), (6, 100), (8, 256)])
    def test_c_contiguous(self, d, n):
        """附录 A8: C-contiguous。"""
        pts = sphere_code(d, n)
        assert pts.flags["C_CONTIGUOUS"]

    @pytest.mark.parametrize("d,n", [(6, 100), (8, 256)])
    def test_unit_sphere(self, d, n):
        """归一化后在单位球面上（L2/L3）。"""
        pts = sphere_code(d, n)
        norms = np.sqrt(np.sum(pts.astype(np.float64) ** 2, axis=1))
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_l4_analytic(self):
        """附录 A5: L4 解析解 θ_i = 2π·i/n。"""
        import math
        n = 8
        pts = sphere_code(2, n)
        for i in range(n):
            theta = 2.0 * math.pi * i / n
            assert pts[i][0] == pytest.approx(math.cos(theta), abs=1e-6)
            assert pts[i][1] == pytest.approx(math.sin(theta), abs=1e-6)

    def test_bases(self):
        """附录 A1: 基数固定。"""
        assert get_bases(6) == (2, 3, 5, 7, 11, 13)
        assert get_bases(8) == (2, 3, 5, 7, 11, 13, 17, 19)

    def test_n_zero(self):
        """n=0 返回空数组。"""
        pts = sphere_code(6, 0)
        assert pts.shape == (0, 6)