"""L4.api.bm25_adapter: BM25 适配器接口（OPT-QUAL-004）。

路径1 不内置 BM25，定义适配器接口供调用方注入。
code 场景（scenario="code"）走 BM25，不走路径1。
"""

from __future__ import annotations
from typing import Protocol


class BM25Adapter(Protocol):
    """BM25 适配器接口（L4 API 层）。

    调用方实现此接口，注入 MatchEngine。
    适配器只返回 (entry_id, bm25_score)，不访问 storage。
    """

    def search(
        self,
        query: str,
        kb_id: str,
        top_k: int,
        user_context: dict,
    ) -> list[tuple[str, float]]:
        """BM25 检索，返回 (entry_id, bm25_score) 列表。

        Args:
            query: 查询文本（原始，未归一化）。
            kb_id: 知识库 ID。
            top_k: 返回前 K 个结果。
            user_context: 用户上下文（user_id, level, roles, dept）。

        Returns:
            按 BM25 score 降序排列的 (entry_id, score) 列表。
            score 为原始 BM25 分数（非负），API 层负责归一化。
        """
        ...


class NullBM25Adapter:
    """空默认实现（未配置 BM25 时使用）。

    返回空列表。scenario="code" 但未注入 BM25 适配器时，
    MatchEngine 返回空 results。
    """

    def search(
        self,
        query: str,
        kb_id: str,
        top_k: int,
        user_context: dict,
    ) -> list[tuple[str, float]]:
        return []