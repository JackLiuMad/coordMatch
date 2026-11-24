# OPT-QUAL-004 规格定义：code 场景路由 BM25

## 背景

code 场景路径1 88% < BM25 100%，且 P99=128.9ms 超标。
路径1 的 DTW 顺序敏感性在排列变体场景是设计边界（非缺陷）。
方向 A：code 场景不走路径1 走 BM25，排除 code 后 P99=45.8ms 达标。

## 4 个规格

### 规格 1：路由层级

**决策**: L4 API 层 + 调用方显式指定，不在 L3 自动检测。

**API 变更**:
- `MatchRequest` 增加可选字段 `scenario: str = "text"`
- 可选值: `"text"`（默认，走路径1）| `"code"`（走 BM25）
- 路径1 引擎不感知"什么是 code 场景"，由调用方决定

**理由**:
- 自动检测"这是代码查询"是启发式，易误判
- 调用方最清楚查询类型
- 路径1 引擎不需要知道"什么是代码场景"

### 规格 2：BM25 从哪来

**决策**: 路径1 不内置 BM25，定义 BM25 适配器接口。

**接口定义** (`src/coordmatch/api/bm25_adapter.py`):

```python
from __future__ import annotations
from typing import Protocol
from .match import MatchResult


class BM25Adapter(Protocol):
    """BM25 适配器接口（L4 API 层）。"""

    def search(
        self,
        query: str,
        kb_id: str,
        top_k: int,
        user_context: dict,
    ) -> list[MatchResult]:
        """BM25 检索，返回 MatchResult 列表。

        Args:
            query: 查询文本（原始，未归一化）。
            kb_id: 知识库 ID。
            top_k: 返回前 K 个结果。
            user_context: 用户上下文（user_id, level, roles, dept）。

        Returns:
            按 BM25 score 降序排列的 MatchResult 列表。
            distance_primary = -bm25_score（统一为距离越小越好）。
            entry_match_start/end = 0（BM25 不提供 alignment）。
        """
        ...


class NullBM25Adapter:
    """空默认实现（未配置 BM25 时使用）。"""

    def search(
        self,
        query: str,
        kb_id: str,
        top_k: int,
        user_context: dict,
    ) -> list[MatchResult]:
        return []
```

**接入方式**:
- `MatchEngine.__init__` 增加 `bm25_adapter: BM25Adapter | None = None`
- 默认 `NullBM25Adapter`（返回空列表）
- 调用方注入自己的 BM25 实现（ES/OpenSearch/自建）

**理由**:
- 路径1 定位是"结构化精确召回通道"，不是"召回全家桶"
- 调用方通常已有 BM25（ES/OpenSearch/自建）
- 接口定义清晰，调用方自己接

### 规格 3：返回格式统一

**决策**: BM25 适配器返回 `list[MatchResult]`，与路径1 统一 schema。

**字段映射**:

| MatchResult 字段 | 路径1 来源 | BM25 来源 |
|-----------------|-----------|----------|
| entry_id | 精排结果 | BM25 检索结果 |
| content_text | DB 查询 | BM25 检索结果（或 DB 查询） |
| distance_primary | DTW 距离 | -bm25_score（统一为越小越好） |
| distance_euclidean | DTW 欧氏距离 | -bm25_score |
| distance_cosine | DTW 余弦距离 | 0.0（BM25 无余弦） |
| rank | 排名（1-based） | 排名（1-based） |
| entry_match_start | 子序列 DTW 匹配起点 | 0（BM25 不提供） |
| entry_match_end | 子序列 DTW 匹配终点 | 0（BM25 不提供） |

**MatchResponse 统一**:
- `query_raw`: 原始查询
- `query_normalized`: 归一化文本（BM25 模式下可能与 raw 相同）
- `uncovered_chars`: 空列表（BM25 不涉及字符覆盖）
- `results`: `list[MatchResult]`（统一 schema）
- `total_candidates`: BM25 检索的候选总数

**理由**: 调用方按统一 schema 处理，不需要两套逻辑。

### 规格 4：路由判定标准

**决策**: 先做显式指定，自动检测作为后续优化。

**显式指定**:
- API 请求带 `scenario: "code"` → 走 BM25 适配器
- API 请求带 `scenario: "text"`（默认）→ 走路径1
- 不指定 scenario → 默认 "text" → 走路径1

**自动检测（OPT-QUAL-006，M5 后续优化）**:
- 不在本期实施
- 如果要做，必须数据驱动（基于查询特征统计），不能拍脑袋
- 候选特征: ASCII 占比、Nq 长度、空格/符号比例等
- 需独立的验证集确认检测准确率

## 实现方案

### 文件变更

| 文件 | 变更 |
|------|------|
| `src/coordmatch/api/bm25_adapter.py` | **新建**: `BM25Adapter` Protocol + `NullBM25Adapter` |
| `src/coordmatch/api/match.py` | `MatchEngine.__init__` 增加 `bm25_adapter` 参数；`match()` 增加 `scenario` 参数，路由到 BM25 或路径1 |
| `src/coordmatch/api/app.py` | `MatchRequest` 增加 `scenario` 字段；`MatchResultModel` 增加 `entry_match_start/end`；match 端点传递 scenario |

### 路由逻辑

```python
# MatchEngine.match()
def match(
    self,
    query_text: str,
    user: UserContext | None = None,
    top_k: int = 10,
    top_n: int = 200,
    scenario: str = "text",
) -> MatchResponse:
    if scenario == "code":
        return self._match_bm25(query_text, user, top_k)
    return self._match_path1(query_text, user, top_k, top_n)
```

### 边界条件

1. `scenario="code"` 但 `bm25_adapter` 是 `NullBM25Adapter` → 返回空 results + 提示"未配置 BM25"
2. `scenario` 不是 "code" 或 "text" → 报错 400
3. BM25 适配器抛异常 → 返回 500 + 错误信息

## 验证方案

1. `scenario="text"` → 路径1 正常工作（回归测试）
2. `scenario="code"` + `NullBM25Adapter` → 返回空 results
3. `scenario="code"` + mock BM25 → 返回 BM25 结果，格式统一
4. 全链路: code 场景路由 BM25 后 P99 < 100ms
5. 330 现有测试不回归

## 不做的事

- 不内置 BM25 实现（调用方自己接）
- 不做自动检测（OPT-QUAL-006 后续）
- 不改路径1 的精排/召回逻辑
- 不改 space_version
## 实现注意事项（5 个澄清点）

### 点 1：distance 归一化

BM25 分数先归一化到 [0,1]，再取负 → distance_primary ∈ [-1, 0]。
- 适配器返回原始 bm25_score（float）
- MatchEngine._match_bm25 负责归一化：`normalized = (score - min_score) / (max_score - min_score + eps)`
- `distance_primary = -normalized`，统一为距离越小越好
- 归一化在本次查询的候选集内做（min-max），与路径1 的融合公式一致

### 点 2：MatchResult 移到 core/contract.py

把 `MatchResult` 和 `MatchResponse` 从 `api/match.py` 挪到 `core/contract.py`。
- MatchResult 是跨层数据契约，属于 L0.contract
- `bm25_adapter.py` 和 `match.py` 都从 `core.contract` 导入，无循环依赖
- 现有代码无外部引用 MatchResult（已确认），挪动无连带修改

### 点 3：适配器返回 entry_id + score，不返回 MatchResult

接口修正：
```python
class BM25Adapter(Protocol):
    def search(
        self,
        query: str,
        kb_id: str,
        top_k: int,
        user_context: dict,
    ) -> list[tuple[str, float]]:  # [(entry_id, bm25_score), ...]
        ...
```

- 适配器只返回 `(entry_id, score)`，不访问 storage，职责单一
- MatchEngine._match_bm25 负责：调用适配器 → 查 DB 填充 content_text → 归一化 → 构造 MatchResult

### 点 4：验证拆三层

a. **结构验证**: `scenario="code"` + `NullBM25Adapter` → 空结果，格式正确
b. **P99 验证**: `scenario="code"` + `MockBM25Adapter`（固定延迟 10ms）→ P99 < 100ms
c. **真实 P99 验证（可选）**: 调用方注入真实 BM25，标注"调用方负责"

### 点 5：L5 SDK scenario 透传

当前无 L5 SDK 代码。规格记录要求：未来 SDK 的 `match()` 方法须增加 `scenario` 参数，
Library 模式和 HTTP 模式都透传，否则两种模式接口不一致。

### 额外：BM25 异常处理

BM25 适配器抛异常 → API 返回 500 + 错误信息。**不降级到路径1**。
- 理由：降级到路径1 会让调用方困惑（期望走 BM25 却走了路径1），错误应显式暴露
- 调用方应自行处理 BM25 失败时的降级逻辑
- 如果未来需要框架层降级，作为 OPT-QUAL-007 后续优化