# DTW 阈值二维区间分析

创建时间: 2026-11-03
关联: OPT-QUAL-012

## 分析目的

auto 模式阈值 Nq≤15 是拍脑袋设定的，未做区间扫描。P4 排查发现 Nq=20 的查询被误用标准 DTW，导致 7/11 精排失败。本分析按场景 × Nq 区间统计 standard vs subsequence DTW 的 Top-5 准确率，为阈值决策提供数据支撑。

## 分析维度

- 维度 1：场景（P3: original/contract/form_variant/code；P4: cross_entry/exact/form_variant/paraphrase/polyphone）
- 维度 2：Nq 区间（≤10, 11-15, 16-20, 21-25, >25）
- 指标：Top-5 准确率

## 样本量标注规则

- **n < 10**：标注"样本不足，结论待验证"
- **10 ≤ n < 30**：中等可信，标注 n
- **n ≥ 30**：可信，标注 n

## P3 评测集结果

| 场景 | Nq区间 | n | standard | subsequence | 差异 | 备注 |
|------|--------|---|----------|-------------|------|------|
| code | >25 | 25 | 25/25=100% | 25/25=100% | = | |
| contract | ≤10 | 23 | 19/23=82.6% | 23/23=100% | **+17.4%** | |
| contract | 11-15 | 2 | 2/2=100% | 2/2=100% | = | 样本不足，结论待验证 |
| form_variant | ≤10 | 25 | 25/25=100% | 25/25=100% | = | |
| original | ≤10 | 20 | 1/20=5.0% | 20/20=100% | **+95.0%** | |
| original | 11-15 | 5 | 1/5=20.0% | 5/5=100% | **+80.0%** | 样本不足，结论待验证 |

## P4 评测集结果

| 场景 | Nq区间 | n | standard | subsequence | 差异 | 备注 |
|------|--------|---|----------|-------------|------|------|
| cross_entry | ≤10 | 20 | 7/20=35.0% | 17/20=85.0% | **+50.0%** | |
| exact | ≤10 | 7 | 6/7=85.7% | 7/7=100% | +14.3% | 样本不足，结论待验证 |
| exact | 11-15 | 13 | 10/13=76.9% | 13/13=100% | **+23.1%** | |
| form_variant | 11-15 | 1 | 1/1=100% | 1/1=100% | = | 样本不足，结论待验证 |
| form_variant | 16-20 | 19 | 14/19=73.7% | 19/19=100% | **+26.3%** | |
| paraphrase | 16-20 | 20 | 16/20=80.0% | 18/20=90.0% | +10.0% | |
| polyphone | 11-15 | 1 | 1/1=100% | 1/1=100% | = | 样本不足，结论待验证 |
| polyphone | 16-20 | 19 | 16/19=84.2% | 19/19=100% | **+15.8%** | |

## 关键发现

### 1. subsequence 在所有场景所有 Nq 区间都不劣化

**零负差异**——没有一个格子出现 subsequence 劣于 standard 的情况。

### 2. code 场景不受 dtw_mode 影响

code 场景全部 Nq>25，走 BM25 路由（OPT-QUAL-004），dtw_mode 不影响 code 场景结果。**不需要按场景分阈值**。

### 3. subsequence 在 Nq 16-20 显著改善

| 场景 | Nq 16-20 改善 |
|------|--------------|
| form_variant | +26.3%（P4 7/11 精排问题的根因） |
| paraphrase | +10.0% |
| polyphone | +15.8% |

### 4. subsequence 在 Nq≤10 也大幅改善

| 场景 | Nq≤10 改善 |
|------|-----------|
| original | +95.0%（P3 original 场景精排问题的根因） |
| contract | +17.4% |
| cross_entry | +50.0% |

## 决策

### 已实施：dtw_mode 默认改为 subsequence，废弃 auto

基于二维分析数据：
- subsequence 在所有场景所有 Nq 区间都不劣化（零负差异）
- code 场景走 BM25，不受 dtw_mode 影响
- subsequence 在多数格子显著优于 standard
- **直接用 subsequence 比调整 auto 阈值更简单且效果更好**

**边界条件（用户批准 2026-11-03）**：
1. 样本量标注：<10 标注"样本不足，结论待验证"，≥30 可信
2. code 场景 Nq<25 风险：subsequence 对 code 安全性仅对 Nq>25 验证，code 一律走 BM25（见 CONTRIBUTING.md）
3. standard DTW 保留为 fallback（dtw_mode="standard" 仍可用）
4. **auto 模式废弃**：只保留 "subsequence"（默认）和 "standard"（fallback）；auto 发出 DeprecationWarning，等价 subsequence

### 历史背景

之前全局子序列 DTW 导致 code 场景 88%→36% 劣化（B2 报批时），但那是因为当时 code 场景也走路径1。现在 code 场景已走 BM25（OPT-QUAL-004），不受 dtw_mode 影响，全局 subsequence 安全。

## 结论

**已实施 dtw_mode 默认改为 subsequence，auto 模式废弃**。standard 保留为可配置 fallback，auto 发出 DeprecationWarning 并等价 subsequence。