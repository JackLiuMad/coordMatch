"""L1 primitives 接口定义（M5 抽象化改造）。

框架 v1.2 §3.3 + G1 修正：接口 + 参考实现模式。
所有 L1 参考实现统一带 Reference 后缀，继承对应接口。

接口清单（3 个）：
  - NormalizerInterface: 文本规范化接口
  - DistanceFunctionInterface: 距离度量接口
  - SphereCodeGeneratorInterface: 球面码生成接口

不进接口的 L1 模块：
  - FeatureEncoder: 换特征 = 换坐标空间 = 数据不兼容
  - IdEncoder: ID 格式冻结于 id_spec.md，换 = 全系统不兼容
  - Tokenizer: "字级"是项目核心定位，换 = 换项目定位
  - halton: sphere_code 内部依赖，附录 A2 锁实现
  - offset_map: Normalizer 输出数据结构，无多种实现可能性
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .normalizer.offset_map import OffsetMap


@dataclass(frozen=True)
class NormalizeResult:
    """规范化结果（L0 契约，M5 从 normalizer.py 提升到此处）。"""
    text: str
    offset_map: OffsetMap
    raw_text: str
    rules_applied: list[str]
    rules_degraded: list[str]


class NormalizerInterface(ABC):
    """文本规范化接口（L1 扩展点）。

    用户可替换场景：行业术语规范器、保留标点、英文规范。
    替换自负其责：参考实现保证 bit-level 一致性，用户实现需自行保证。

    契约:
        normalize(text) 返回 NormalizeResult，其中 text 为规范化后文本，
        offset_map 记录 norm_pos ↔ raw_pos 映射。
    """

    @abstractmethod
    def normalize(self, text: str) -> NormalizeResult:
        """规范化文本，返回规范化结果 + 偏移映射。"""
        ...


class DistanceFunctionInterface(ABC):
    """距离度量接口（L1 扩展点）。

    用户可替换场景：分块加权、不同度量。
    不影响坐标空间定义，仅用于精排阶段。

    契约:
        distance(a, b, dim) 返回非负 float，只计算前 dim 维。
        同向量距离为 0，满足三角不等式（欧氏）/ 不满足（余弦距离）。
    """

    @abstractmethod
    def distance(self, a: np.ndarray, b: np.ndarray, dim: int) -> float:
        """计算两个向量的距离（前 dim 维）。"""
        ...


class SphereCodeGeneratorInterface(ABC):
    """球面码生成接口（L1 扩展点，框架 v1.2 §4.1 规划）。

    用户可替换场景：路径2 换算法（如 Sobol 替代 Halton）。
    替换需升 space_version + 重新生成坐标数据。

    契约:
        generate(d, n) 返回 (n, d) float32 数组，C-contiguous。
        同一环境重跑 bit-level 一致。
    """

    @abstractmethod
    def generate(self, d: int, n: int) -> np.ndarray:
        """生成球面码。

        Args:
            d: 维度
            n: 点数

        Returns:
            (n, d) float32 数组，C-contiguous
        """
        ...