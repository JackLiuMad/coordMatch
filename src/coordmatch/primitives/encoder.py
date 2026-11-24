"""L1.encoder: 特征编码器（参考实现 DefaultEncoderReference）。

S 段坐标生成（方案 §5.1.1 + coordinate_spec.md）：
  L1: 16 维 one-hot（n=12，溢出 hash(cls)%16）
  L2: 8 维球面码（Halton+Box-Muller+归一化，n=实际 L2 类别数）
  L3: 6 维球面码（同上，n=实际 L3 类别数）
  L4: 2 维圆周解析解（θ_i=2π·i/n，n=该 L3 下实际叶节点数）

归一化顺序（方案 §5.1.2）：
  1. 各块内部 L2 归一化
  2. 乘块权重
  3. 拼接 192 维
  4. 以"零"为原点平移
  5. 平移后不再归一化

G 段：结构类型（11 种）+ 笔画桶（5 种），数据源 chinese-characters-decomposition。
P 段：声母（22 种）+ 韵母（37 种），数据源 pypinyin。
R 段：部首语义（6 类）+ 部首编号（202 个），数据源 GF0011-2009 + chinese_dictionary。
"""

from __future__ import annotations
import numpy as np
from typing import Any

from .sphere_code import sphere_code
from .distance import l2_normalize
from ..core.contract import (
    COORD_DIMS, COORD_FULL_DIM, S_SUB_DIMS, P_SUB_DIMS,
    P_INITIAL_COUNT, P_FINAL_COUNT,
    G_SUB_DIMS, G_STRUCTURE_TYPE_COUNT, G_STROKE_BUCKET_COUNT,
    R_SUB_DIMS, R_RADICAL_SEMANTIC_COUNT, R_RADICAL_ID_COUNT,
    DEFAULT_BLOCK_WEIGHTS, CharFeatures, CharCoordinate,
)
from ..core.language_profile import LanguageProfile
from ..core.zh_profile import ChineseProfile


class FeatureEncoder:
    """特征编码器（DefaultEncoderReference）。

    初始化时预计算所有球面码，后续 encode 调用为纯查表 + 拼接。
    保证 bit-level 一致（球面码锁实现 + 确定性查表）。

    Args:
        semantic_tree: 语义树 JSON 数据。
        block_weights: 块权重覆盖（可选）。
        profile: 语言Profile（可选，默认ChineseProfile）。
    """

    def __init__(
        self,
        semantic_tree: dict[str, Any],
        block_weights: dict[str, float] | None = None,
        profile: LanguageProfile | None = None,
    ):
        self.profile = profile or ChineseProfile
        self.block_weights = block_weights or dict(self.profile.block_weights)
        self._build_l4_mapping(semantic_tree)
        self._precompute_sphere_codes(semantic_tree)
        self._precompute_p_sphere_codes()
        self._precompute_g_sphere_codes()
        self._precompute_r_sphere_codes()

    def _build_l4_mapping(self, tree: dict[str, Any]) -> None:
        """构建 L4 全局 ID → (parent_l3, local_index) 映射。"""
        l4_classes = tree["layers"]["L4"]["classes"]
        by_l3: dict[int, list[int]] = {}
        for cls in l4_classes:
            l3 = cls["parent_l3"]
            by_l3.setdefault(l3, []).append(cls["id"])
        self._l4_local_index: dict[int, tuple[int, int]] = {}
        self._l4_count_per_l3: dict[int, int] = {}
        for l3, l4_ids in by_l3.items():
            l4_ids_sorted = sorted(l4_ids)
            self._l4_count_per_l3[l3] = len(l4_ids_sorted)
            for local_idx, global_id in enumerate(l4_ids_sorted):
                self._l4_local_index[global_id] = (l3, local_idx)

    def _precompute_sphere_codes(self, tree: dict[str, Any]) -> None:
        """预计算 L2/L3/L4 球面码（附录 A 锁实现）。"""
        l1_count = tree["layers"]["L1"]["count"]
        l2_count = tree["layers"]["L2"]["count"]
        l3_count = tree["layers"]["L3"]["count"]

        self._l1_count = l1_count
        self._l2_count = l2_count
        self._l3_count = l3_count

        s_sub_dims = self.profile.s_sub_dims
        self._l2_codes = sphere_code(s_sub_dims["L2"], l2_count)
        self._l3_codes = sphere_code(s_sub_dims["L3"], l3_count)

        self._l4_codes: dict[int, np.ndarray] = {}
        for l3, n_l4 in self._l4_count_per_l3.items():
            self._l4_codes[l3] = sphere_code(s_sub_dims["L4"], n_l4)

    def _precompute_p_sphere_codes(self) -> None:
        """预计算 P 段声母/韵母球面码（附录 A 锁实现）。"""
        p_cfg = self.profile.segment("P")
        self._p_initial_codes = sphere_code(p_cfg.sub_dims["initial"], p_cfg.category_counts["initial"])
        self._p_final_codes = sphere_code(p_cfg.sub_dims["final"], p_cfg.category_counts["final"])

    def _precompute_g_sphere_codes(self) -> None:
        """预计算 G 段结构类型/笔画桶球面码。"""
        g_cfg = self.profile.segment("G")
        self._g_structure_codes = sphere_code(g_cfg.sub_dims["structure"], g_cfg.category_counts["structure_type"])
        self._g_stroke_codes = sphere_code(g_cfg.sub_dims["stroke"], g_cfg.category_counts["stroke_bucket"])

    def _precompute_r_sphere_codes(self) -> None:
        """预计算 R 段部首语义/部首编号球面码。"""
        r_cfg = self.profile.segment("R")
        self._r_semantic_codes = sphere_code(r_cfg.sub_dims["semantic"], r_cfg.category_counts["radical_semantic"])
        self._r_id_codes = sphere_code(r_cfg.sub_dims["id"], r_cfg.category_counts["radical_id"])

    def encode_l1(self, l1_id: int) -> np.ndarray:
        """L1 one-hot 编码（16 维）。

        n ≤ 16 时直接 one-hot；n > 16 时 hash(cls) % 16。
        """
        dim = self.profile.s_sub_dims["L1"]
        vec = np.zeros(dim, dtype=np.float32)
        idx = l1_id if l1_id < dim else hash(l1_id) % dim
        vec[idx] = 1.0
        return vec

    def encode_l2(self, l2_id: int) -> np.ndarray:
        """L2 球面码查表（8 维）。"""
        return self._l2_codes[l2_id].copy()

    def encode_l3(self, l3_id: int) -> np.ndarray:
        """L3 球面码查表（6 维）。"""
        return self._l3_codes[l3_id].copy()

    def encode_l4(self, l3_id: int, l4_id: int) -> np.ndarray:
        """L4 圆周解析解查表（2 维）。

        需要全局 l4_id 来查 local_index，再从该 L3 的预计算码表中取。
        """
        l3, local_idx = self._l4_local_index[l4_id]
        return self._l4_codes[l3][local_idx].copy()

    def encode_s_coordinate(
        self, l1_id: int, l2_id: int, l3_id: int, l4_id: int,
    ) -> np.ndarray:
        """S 段坐标生成（32 维 = L1(16) + L2(8) + L3(6) + L4(2)）。

        步骤（方案 §5.1.2）：
          1. 拼接 L1+L2+L3+L4 → 32 维
          2. L2 归一化
          3. 乘块权重 s
        """
        l1_coord = self.encode_l1(l1_id)
        l2_coord = self.encode_l2(l2_id)
        l3_coord = self.encode_l3(l3_id)
        l4_coord = self.encode_l4(l3_id, l4_id)

        s_raw = np.concatenate([l1_coord, l2_coord, l3_coord, l4_coord])
        s_normalized = l2_normalize(s_raw)
        s_weighted = (s_normalized * self.block_weights["s"]).astype(np.float32)
        return np.ascontiguousarray(s_weighted)

    def encode_g_coordinate(
        self, structure_type_idx: int = 0, stroke_bucket_idx: int = 0,
    ) -> np.ndarray:
        """G 段坐标生成（8 维 = 结构类型(4) + 笔画桶(4)）。

        步骤（方案 §5.1.2，同 S/P 段）：
          1. 结构类型球面码查表 4 维 + 笔画桶球面码查表 4 维 → 8 维
          2. L2 归一化
          3. 乘块权重 g
        """
        structure_coord = self._g_structure_codes[structure_type_idx].copy()
        stroke_coord = self._g_stroke_codes[stroke_bucket_idx].copy()

        g_raw = np.concatenate([structure_coord, stroke_coord])
        g_normalized = l2_normalize(g_raw)
        g_weighted = (g_normalized * self.block_weights["g"]).astype(np.float32)
        return np.ascontiguousarray(g_weighted)

    def encode_p_coordinate(self, initial_idx: int, final_idx: int) -> np.ndarray:
        """P 段坐标生成（8 维 = 声母(4) + 韵母(4)）。

        步骤（方案 §5.1.2，同 S 段）：
          1. 声母球面码查表 4 维 + 韵母球面码查表 4 维 → 8 维
          2. L2 归一化
          3. 乘块权重 p
        """
        initial_coord = self._p_initial_codes[initial_idx].copy()
        final_coord = self._p_final_codes[final_idx].copy()

        p_raw = np.concatenate([initial_coord, final_coord])
        p_normalized = l2_normalize(p_raw)
        p_weighted = (p_normalized * self.block_weights["p"]).astype(np.float32)
        return np.ascontiguousarray(p_weighted)

    def encode_r_coordinate(
        self, radical_semantic_idx: int = 0, radical_id_idx: int = 0,
    ) -> np.ndarray:
        """R 段坐标生成（16 维 = 部首语义(8) + 部首编号(8)）。

        步骤（方案 §5.1.2，同 S/P/G 段）：
          1. 部首语义球面码查表 8 维 + 部首编号球面码查表 8 维 → 16 维
          2. L2 归一化
          3. 乘块权重 r
        """
        semantic_coord = self._r_semantic_codes[radical_semantic_idx].copy()
        id_coord = self._r_id_codes[radical_id_idx].copy()

        r_raw = np.concatenate([semantic_coord, id_coord])
        r_normalized = l2_normalize(r_raw)
        r_weighted = (r_normalized * self.block_weights["r"]).astype(np.float32)
        return np.ascontiguousarray(r_weighted)

    def encode_full_coordinate(
        self,
        l1_id: int, l2_id: int, l3_id: int, l4_id: int,
        initial_idx: int = 0, final_idx: int = 0,
        structure_type_idx: int = 0, stroke_bucket_idx: int = 0,
        radical_semantic_idx: int = 0, radical_id_idx: int = 0,
        origin_coord: np.ndarray | None = None,
    ) -> np.ndarray:
        """完整坐标生成（192 维）。

        步骤（方案 §5.1.2）：
          1. 各块内部 L2 归一化 + 乘权重
          2. 拼接 192 维
          3. 以原点平移（若提供）
          4. 不再归一化
        """
        g = self.encode_g_coordinate(structure_type_idx, stroke_bucket_idx)
        p = self.encode_p_coordinate(initial_idx, final_idx)
        r = self.encode_r_coordinate(radical_semantic_idx, radical_id_idx)
        s = self.encode_s_coordinate(l1_id, l2_id, l3_id, l4_id)
        l = np.zeros(self.profile.coord_dims["L"], dtype=np.float32)
        c = np.zeros(self.profile.coord_dims["C"], dtype=np.float32)

        coord_full = np.concatenate([g, p, r, s, l, c]).astype(np.float32)
        coord_full = np.ascontiguousarray(coord_full)

        if origin_coord is not None:
            coord_full = np.ascontiguousarray(
                (coord_full - origin_coord).astype(np.float32)
            )

        return coord_full

    def get_origin_coordinate(
        self,
        char_to_ids: dict[str, tuple[int, int, int, int]],
        origin_char: str = "零",
        char_to_pinyin: dict[str, tuple[int, int]] | None = None,
        char_to_gr: dict[str, tuple[int, int, int, int]] | None = None,
    ) -> np.ndarray:
        """获取原点字符的坐标（用于平移）。

        若原点字符不在语义树中，返回全零向量（方案 §5.1.3 未登录字处理）。
        char_to_pinyin: char → (initial_idx, final_idx)，用于 P 段坐标。
        char_to_gr: char → (structure_type_idx, stroke_bucket_idx,
                            radical_semantic_idx, radical_id_idx)，用于 G/R 段坐标。
        """
        if origin_char in char_to_ids:
            l1, l2, l3, l4 = char_to_ids[origin_char]
            initial_idx, final_idx = 0, 0
            if char_to_pinyin and origin_char in char_to_pinyin:
                initial_idx, final_idx = char_to_pinyin[origin_char]
            structure_type_idx, stroke_bucket_idx = 0, 0
            radical_semantic_idx, radical_id_idx = 0, 0
            if char_to_gr and origin_char in char_to_gr:
                (structure_type_idx, stroke_bucket_idx,
                 radical_semantic_idx, radical_id_idx) = char_to_gr[origin_char]
            return self.encode_full_coordinate(
                l1, l2, l3, l4, initial_idx, final_idx,
                structure_type_idx, stroke_bucket_idx,
                radical_semantic_idx, radical_id_idx,
            )
        return np.zeros(self.profile.coord_full_dim, dtype=np.float32)