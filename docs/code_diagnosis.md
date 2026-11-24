# code 场景诊断报告

## 概述

- code 查询数: 25
- 路径1 命中: 22/25 = 88.0%
- BM25 命中: 25/25
- 失败数: 3

## 失败归因

| 归因 | 数量 | 占比 |
|------|------|------|
| 召回失败 | 0 | 0% |
| 精排失败 | 3 | 100% |
| ASCII覆盖不足 | 0 | 0% |

## ASCII 覆盖率

- 范围: 100.0%-100.0%
- 均值: 100.0%
- 覆盖率 < 100% 的查询: 0

## 召回阶段

| 召回路 | 命中/总数 |
|--------|----------|
| Trie | 25/25 |
| Inv | 25/25 |
| N2 (bloom) | 5/25 |
| N3 (bloom) | 1/25 |
| 融合 | 25/25 |

## 失败案例详情

### c002: 精排失败

- 查询: `active status if == and deny_access user_role == guest then`
- 期望: entry_0052 = `if user_role == guest and status == active then deny_access`
- Nq=57, Ne=59, ASCII覆盖=100.0%
- 融合排名: 11, P1排名: -1, BM25排名: 0
- Top-5: ['entry_0053', 'entry_0051', 'entry_0071', 'entry_0070', 'entry_0069']

### c005: 精排失败

- 查询: `8080 30 timeout host port config localhost server`
- 期望: entry_0055 = `config server host localhost port 8080 timeout 30`
- Nq=49, Ne=49, ASCII覆盖=100.0%
- 融合排名: 2, P1排名: -1, BM25排名: 1
- Top-5: ['entry_0056', 'entry_0054', 'entry_0061', 'entry_0057', 'entry_0058']

### c013: 精排失败

- 查询: `allow_registration if country >= then 18 age and CN ==`
- 期望: entry_0063 = `if country == CN and age >= 18 then allow_registration`
- Nq=53, Ne=54, ASCII覆盖=100.0%
- 融合排名: 10, P1排名: -1, BM25排名: 1
- Top-5: ['entry_0064', 'entry_0062', 'entry_0060', 'entry_0061', 'entry_0057']

## 结论

code 场景失败 3/25 = 12.0%，归因分布:

- **精排失败**: 3 个

精排失败表明召回成功但 DTW 排序未能将期望条目排入 Top-10，
可能原因: 排列变体的词序差异导致 DTW 距离偏大，被其他相似条目超过。
