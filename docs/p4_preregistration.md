# P4 评测预注册文档

## 1. 评测目的

验证路径1 结构化候选对 LLM 回答/引用质量的提升：

> P4：LLM 拿到结构化候选后回答/引用质量有可测提升

## 2. 评测集

### 2.1 构造方案

| 来源 | 数量 | 说明 |
|------|------|------|
| 独立方构造 | 60 题 | 独立方不参与路径1 开发，按 category 分布构造 |
| 公开 QA 改写 | 40 题 | CMRC/DuReader/WebQA 改写 |
| 兜底 | 100 题 | 独立方不可得则全部公开 QA 改写 |

### 2.2 Category 分布

| Category | 说明 | 最低题数 |
|----------|------|----------|
| exact | 精确匹配 | 10 |
| paraphrase | 同义改写 | 10 |
| polyphone | 多音字 | 10 |
| form_variant | 形近/异体 | 10 |
| cross_entry | 跨条目 | 10 |

### 2.3 JSON Schema

```json
{
  "version": "p4-eval-v1",
  "items": [
    {
      "id": "q001",
      "query": "用户查询文本",
      "kb_id": "kb-xxx",
      "expected_entry_ids": ["entry-001", "entry-002"],
      "expected_snippet": "期望命中的原文片段",
      "category": "exact|paraphrase|polyphone|form_variant|cross_entry",
      "difficulty": "easy|medium|hard",
      "source": "independent|cmrc|dureader|webqa"
    }
  ]
}
```

## 3. 对比设置

### 3.1 三组对比

| 组 | 检索方式 | LLM | Prompt | Temperature |
|----|----------|-----|--------|-------------|
| A | BM25 Top-5 → LLM | Qwen2.5-72B | 统一 | 0 |
| B | 向量 Top-5 → LLM | Qwen2.5-72B | 统一 | 0 |
| C | 路径1 Top-5 → LLM | Qwen2.5-72B | 统一 | 0 |

### 3.2 基线配置

- **BM25**: rank_bm25 库，k1=1.5, b=0.75，jieba 分词
- **向量检索**: sentence-transformers (BAAI/bge-small-zh-v1.5) + FAISS IndexFlatIP
- **路径1**: 本系统，top_k=5, top_n=200

## 4. 指标定义

| 指标 | 定义 | 计算方式 |
|------|------|----------|
| 引用准确率 | LLM 引用的片段是否真在候选且在原文 | 人工/自动判定 |
| 答案 F1 | LLM 答案与标准答案的 F1 | token 级 F1 |
| 幻觉率 | LLM 说出候选内没有信息的比例 | 人工判定 |
| 定位准确率 | 引用片段是否落在正确条目位置 | 偏移匹配 |

## 5. "显著"定义（预注册）

路径1 组在 **引用准确率** 或 **定位准确率** 上提升 ≥ 5 个点 且 p < 0.05。

统计检验：
- 配对 t 检验（n=100，α=0.05，双尾）
- bootstrap 1000 次重采样，取 95% CI

## 6. 预注册协议

1. 冻结评测集（SHA-256 公开）
2. 冻结对比设置（三组、Top-5、temperature=0）
3. 冻结指标定义（见 §4）
4. 冻结"显著"阈值（≥ 5 点 + p < 0.05）
5. 公开到本文件（docs/p4_preregistration.md）
6. 跑实验，输出报告，不再调整

## 7. 独立方构造协议

1. 独立方拿到 kb_entry 导出（含原文，不含坐标/特征/ID）
2. 独立方按 category 分布构造 60 题（每类 ≥ 10 题）
3. 独立方交付评测集 JSON + 构造说明文档
4. 路径1 开发方在预注册前不得查看评测集内容

## 8. 公开 QA 改写协议

1. 从 CMRC/DuReader/WebQA 抽取 40 题
2. 改写规则：替换实体名（避免数据集泄漏）、调整问法、映射到 kb_entry
3. 改写后由第二人复核（expected_entry_ids 与原文核对）

## 9. 当前状态

- **预注册文档**: 本文件已完成（2026-11-02）
- **评测集**: 待构造（需独立方或公开 QA 改写）
- **LLM 访问**: 需 Qwen2.5-72B API
- **向量基线**: 需 sentence-transformers + FAISS + BAAI/bge-small-zh-v1.5 模型

## 10. 执行计划

1. 构造评测集（独立方 60 题 + 公开 QA 改写 40 题）
2. 冻结评测集 SHA-256
3. 部署三组检索系统
4. 对每题：三组各跑一次，LLM 生成回答
5. 计算指标，输出 docs/p4_eval_report.md
6. 统计检验，判定显著性