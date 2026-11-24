"""M5 L1 接口契约测试。

验证 3 个 L1 接口的参考实现满足接口契约：
  - NormalizerInterface / OpenCCNormalizerReference
  - DistanceFunctionInterface / EuclideanDistanceReference / CosineDistanceReference
  - SphereCodeGeneratorInterface / HaltonBoxMullerReference
"""

from __future__ import annotations

import numpy as np
import pytest

from coordmatch.primitives.interfaces import (
    NormalizerInterface,
    DistanceFunctionInterface,
    SphereCodeGeneratorInterface,
    NormalizeResult,
)
from coordmatch.primitives.normalizer.normalizer import (
    OpenCCNormalizerReference,
    Normalizer,
)
from coordmatch.primitives.distance import (
    EuclideanDistanceReference,
    CosineDistanceReference,
)
from coordmatch.primitives.sphere_code import HaltonBoxMullerReference


class TestNormalizerInterface:
    """NormalizerInterface 契约测试。"""

    def test_reference_inherits_interface(self):
        assert issubclass(OpenCCNormalizerReference, NormalizerInterface)

    def test_alias_is_reference(self):
        assert Normalizer is OpenCCNormalizerReference

    def test_normalize_returns_normalize_result(self):
        norm = OpenCCNormalizerReference()
        result = norm.normalize("测试文本")
        assert isinstance(result, NormalizeResult)
        assert isinstance(result.text, str)
        assert result.raw_text == "测试文本"

    def test_normalize_empty_string(self):
        norm = OpenCCNormalizerReference()
        result = norm.normalize("")
        assert result.text == ""

    def test_cannot_instantiate_interface(self):
        with pytest.raises(TypeError):
            NormalizerInterface()


class TestDistanceFunctionInterface:
    """DistanceFunctionInterface 契约测试。"""

    def test_euclidean_inherits_interface(self):
        assert issubclass(EuclideanDistanceReference, DistanceFunctionInterface)

    def test_cosine_inherits_interface(self):
        assert issubclass(CosineDistanceReference, DistanceFunctionInterface)

    def test_euclidean_non_negative(self):
        dist = EuclideanDistanceReference()
        a = np.zeros(64, dtype=np.float32)
        b = np.ones(64, dtype=np.float32)
        assert dist.distance(a, b, 64) >= 0

    def test_euclidean_same_vector_zero(self):
        dist = EuclideanDistanceReference()
        a = np.ones(64, dtype=np.float32)
        assert dist.distance(a, a, 64) == pytest.approx(0.0, abs=1e-6)

    def test_euclidean_dim_limit(self):
        dist = EuclideanDistanceReference()
        a = np.zeros(64, dtype=np.float32)
        b = np.zeros(64, dtype=np.float32)
        a[0] = 3.0
        b[0] = 0.0
        a[32] = 5.0
        b[32] = 0.0
        assert dist.distance(a, b, 32) == pytest.approx(3.0)

    def test_cosine_in_range_0_to_2(self):
        dist = CosineDistanceReference()
        a = np.array([1.0, 0.0] + [0.0] * 62, dtype=np.float32)
        b = np.array([0.0, 1.0] + [0.0] * 62, dtype=np.float32)
        d = dist.distance(a, b, 64)
        assert 0.0 <= d <= 2.0

    def test_cosine_same_vector_zero(self):
        dist = CosineDistanceReference()
        a = np.array([1.0, 2.0] + [0.0] * 62, dtype=np.float32)
        assert dist.distance(a, a, 64) == pytest.approx(0.0, abs=1e-6)

    def test_cannot_instantiate_interface(self):
        with pytest.raises(TypeError):
            DistanceFunctionInterface()


class TestSphereCodeGeneratorInterface:
    """SphereCodeGeneratorInterface 契约测试。"""

    def test_reference_inherits_interface(self):
        assert issubclass(HaltonBoxMullerReference, SphereCodeGeneratorInterface)

    def test_generate_shape(self):
        gen = HaltonBoxMullerReference()
        result = gen.generate(3, 10)
        assert result.shape == (10, 3)
        assert result.dtype == np.float32

    def test_generate_c_contiguous(self):
        gen = HaltonBoxMullerReference()
        result = gen.generate(3, 10)
        assert result.flags["C_CONTIGUOUS"]

    def test_generate_d2_analytic(self):
        gen = HaltonBoxMullerReference()
        result = gen.generate(2, 4)
        assert result.shape == (4, 2)
        norms = np.sqrt(np.sum(result ** 2, axis=1))
        for n in norms:
            assert n == pytest.approx(1.0, abs=1e-5)

    def test_generate_n0_empty(self):
        gen = HaltonBoxMullerReference()
        result = gen.generate(3, 0)
        assert result.shape == (0, 3)

    def test_generate_bit_level_deterministic(self):
        gen = HaltonBoxMullerReference()
        r1 = gen.generate(3, 10)
        r2 = gen.generate(3, 10)
        assert np.array_equal(r1, r2)

    def test_cannot_instantiate_interface(self):
        with pytest.raises(TypeError):
            SphereCodeGeneratorInterface()