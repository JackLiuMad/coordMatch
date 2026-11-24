"""L1.distance: 距离与归一化工具（框架 F1 修正：l2_normalize 从 L0 积到此处）。

M5 抽象化：euclidean/cosine_distance 包装为参考实现类，继承 DistanceFunctionInterface。
旧裸函数保留为向后兼容别名。

参考实现：EuclideanDistanceReference / CosineDistanceReference。
精排距离用纯欧氏（R9：坐标存加权值，距离不乘权重）。
"""

from __future__ import annotations
import numpy as np

from .interfaces import DistanceFunctionInterface


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2 归一化（依赖 numpy，故放 L1 不放 L0）。"""
    norm = np.sqrt(np.sum(vec ** 2))
    if norm < 1e-10:
        return vec
    return vec / norm


class EuclideanDistanceReference(DistanceFunctionInterface):
    """纯欧氏距离参考实现（R9：不乘权重，权重已在坐标生成时用一次）。

    只计算前 dim 维（精排时 active_dims < 64）。
    """

    def distance(self, a: np.ndarray, b: np.ndarray, dim: int) -> float:
        diff = a[:dim] - b[:dim]
        return float(np.sqrt(np.sum(diff ** 2)))


class CosineDistanceReference(DistanceFunctionInterface):
    """余弦距离参考实现（1 - cosine similarity，前 dim 维）。

    备选指标，P3 双距离对比用。
    """

    def distance(self, a: np.ndarray, b: np.ndarray, dim: int) -> float:
        na = np.sqrt(np.sum(a[:dim] ** 2))
        nb = np.sqrt(np.sum(b[:dim] ** 2))
        if na < 1e-10 or nb < 1e-10:
            return 1.0
        return 1.0 - float(np.sum(a[:dim] * b[:dim]) / (na * nb))


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    """纯欧氏距离（向后兼容，计算全部维度）。"""
    diff = a - b
    return float(np.sqrt(np.sum(diff ** 2)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度（向后兼容，备选指标，P3 双距离对比用）。"""
    na = np.sqrt(np.sum(a ** 2))
    nb = np.sqrt(np.sum(b ** 2))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离 = 1 - cosine（向后兼容，计算全部维度）。"""
    return 1.0 - cosine(a, b)