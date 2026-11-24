# coordmatch

**字级语义坐标匹配，form_variant 检索召回专用通道。**

**支持 64 维全量坐标（字形、拼音、部首、语义）** — G 段 8 维（结构类型 + 笔画桶）+ P 段 8 维（声母 + 韵母）+ R 段 16 维（部首语义 + 部首编号）+ S 段 32 维（语义树 L1-L4），四段均有真实数据填充。

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## 1. 这是什么

coordmatch 把汉字映射到 192 维物理坐标 + 20 字符结构化 ID，用 Trie + 位置窗口倒排 + n-gram 签名做召回，双距离 DTW 做精排。全程确定性、可复现、不依赖 LLM。

**核心价值**：form_variant（繁简变体）检索召回 +28 点 vs BM25（100% vs 72%），BM25 做不了的繁简混合匹配是本项目存在的理由。

## 2. 快速开始

```bash
pip install coordmatch coordmatch-data
```

```python
from coordmatch.core.config import get_data_dir
from coordmatch.storage.schema import init_db
from coordmatch.storage.store import Store
from coordmatch.engine.indexer import Indexer
from coordmatch.engine.parser import parse_documents
from coordmatch.primitives.normalizer.normalizer import Normalizer
from coordmatch.service.api.match import MatchEngine

# 初始化
data_dir = get_data_dir()
conn = init_db("index.db")
store = Store(conn)
char_id_map = Indexer.load_char_id_map(data_dir / "char_id_map.csv")
normalizer = Normalizer(skip_punctuation=True)
indexer = Indexer(store, char_id_map, "v1.0", "tn-v1.0")

# 索引条目
norm = normalizer.normalize("甲方提供的产品保修期")
indexer.index_entry("doc_001", "kb1", norm.text, "甲方提供的产品保修期", norm.offset_map.to_list())
store.commit()

# 查询
engine = MatchEngine(data_dir, conn)
result = engine.match("曱方提供的产品保修期")  # 繁体变体
for r in result.results:
    print(f"  {r.entry_id}: {r.content_text} (distance={r.distance_primary:.3f})")
```

## 3. 做什么 / 不做什么

### 做（路径1 通道）

| 场景 | 路径1 vs BM25 | 说明 |
|------|--------------|------|
| form_variant | **+28 点**（100% vs 72%） | 繁简变体匹配，核心价值，BM25 做不了 |
| exact | +5 点 | 精确匹配 + alignment + 顺序敏感 |
| paraphrase | +5 点 | 近义改写 |
| original | 持平 | 子串匹配，提供 alignment 位置 |
| contract | 持平 | 合同条款，提供顺序敏感 |

### 真实案例：《民法典》条款检索

我们在 **1260 条真实的《中华人民共和国民法典》条款**上进行了验证，针对繁简变体条款片段检索（如：查询"民事主體的人身權利財產權利受法律保護"匹配第三条原文），路径1 实现了 **100% 的完美匹配**，这是传统 BM25 无法做到的。详见 `docs/real_world_validation.md`。

一键复现：

```bash
python examples/real_world_civil_law.py
```

### 不做（走 BM25 路由）

| 场景 | 路径1 vs BM25 | 路由 | 原因 |
|------|--------------|------|------|
| code | -12 点 | `scenario="code"` → BM25 | DTW 顺序敏感性在排列变体场景是劣势 |
| cross_entry | -7 点 | `scenario="cross_entry"` → BM25 | 短关键词跨条目不适用 |

### 可选验证

| 指标 | 结果 | 定位 |
|------|------|------|
| P4 LLM 引用准确率 | 500 题，总体 -0.2% | **可选验证，不作验收门槛**（评测方式引入 LLM 不可控变量） |

## 4. 性能

10 万条目，Top-10 查询（详见 `docs/m6_sqlite_perf_report.md`）：

| 后端 | P99 | P50 | 索引吞吐 | 适用场景 |
|------|-----|-----|---------|---------|
| **SQLite（默认）** | 95ms | 73ms | 797 条/s | 开发、单机、测试、小规模 |
| PG（生产选项） | 45ms | 30ms | ~2000 条/s | 大并发、大规模、低延迟要求 |

**测试环境**：Intel i7-8700K (6核12线程, 3.70GHz), 32GB RAM, Windows 10, Python 3.13。使用更高配置的设备（更多核心、更快 CPU、更大内存）可获得更优的 P99 和吞吐表现。

**边界建议**：
- SQLite P99 = 95ms（10 万条目），接近 100ms 阈值
- PG P99 = 45ms，快 2 倍
- **若条目数超过 20 万或并发查询超过 5，建议直接使用 PG**

- 默认 SQLite：零依赖开箱即用（Python 标准库自带）
- 从 0.x 升级到 1.0：默认后端从 Parquet/PG 改为 SQLite（破坏性变更，见 `CHANGELOG.md`）

## 5. 架构

### L0-L5 六层

```
core/       L0  契约与配置（contract, config, errors）
primitives/ L1  坐标空间定义（normalizer, distance, sphere_code, encoder, tokenizer）
storage/    L2  存储层（store, schema, interfaces, cache_config, startup_check）
engine/     L3  匹配引擎（matcher, reranker, trie_index, bloom_index, inverted_index, indexer, ...）
service/    L4  服务层（api/match, api/app, cli/cli）
integration/ L5 集成测试
```

### 8 个扩展接口（M5 抽象化）

| 层 | 接口 | 参考实现 | 可替换场景 |
|----|------|---------|-----------|
| L1 | `NormalizerInterface` | OpenCCNormalizerReference | 行业术语规范器、保留标点 |
| L1 | `DistanceFunctionInterface` | EuclideanDistanceReference | 分块加权、自定义度量 |
| L1 | `SphereCodeGeneratorInterface` | HaltonBoxMullerReference | 路径2 换算法 |
| L2 | `EntryStoreInterface` | SqliteEntryStoreReference | PG/DuckDB |
| L2 | `InvertedIndexInterface` | SqliteInvertedIndexReference | PG/SQLite |
| L2 | `BloomIndexInterface` | SqliteBloomIndexReference | 内存/Redis |
| L2 | `SeqStoreInterface` | （M6 独立实现） | Parquet/SQLite 分片 |
| L2 | `CoordinateStoreInterface` | （M6 独立实现） | Parquet/SQLite/S3 |

**不抽的组件**（换 = 换坐标空间 = 数据不兼容）：FeatureEncoder、IdEncoder、Tokenizer。

详见 `docs/m5_interface_list.md`。

## 6. 评测

### P3 检索召回（唯一效果验收指标，通过）

评测集 100 题，4 场景各 25 题：

| 场景 | 路径1 | BM25 | 差异 |
|------|-------|------|------|
| form_variant | 100% | 72% | **+28%** |
| exact | 100% | 100% | +0% |
| original | 100% | 100% | +0% |
| contract | 100% | 100% | +0% |
| **总体 Top-10** | **100%** | **93%** | **+7%** |

P99 = 44.6ms（PG）/ 95.1ms（SQLite），均 < 100ms 达标。（测试环境：i7-8700K, 32GB RAM, Win10, Python 3.13）

### P4 LLM 引用准确率（可选验证，不作门槛）

500 题，5 场景各 100 题：

| 场景 | 路径1 | BM25 | 差异 |
|------|-------|------|------|
| exact | 90% | 86% | +4% |
| form_variant | 94% | 95% | -1% |
| paraphrase | 89% | 85% | +4% |
| cross_entry | 69% | 76% | -7% |
| polyphone | 92% | 93% | -1% |
| **总体** | — | — | **-0.2%** |

P4 不作为验收门槛，原因是评测方式引入 LLM 不可控变量（P3 召回 100% 但 P4 引用 69-94%，差距是 LLM 行为问题）。详见 `docs/evaluation_report.md`。

## 7. 测试与验证

### 全量回归测试

```bash
PYTHONPATH="src;coordmatch-data/src" python -m pytest tests/ -q
```

### 基准与确定性验证脚本

| 脚本 | 用途 | 命令 |
|------|------|------|
| `scripts/run_horizontal_benchmark.py` | 5 场景横向对比（coordmatch vs BM25） | `python scripts/run_horizontal_benchmark.py` |
| `scripts/benchmark_p99.py` | P99 延迟基准测试 | `python scripts/benchmark_p99.py` |
| `scripts/verify_reproducibility.py` | 坐标数据确定性验证（重跑 SHA256 一致） | `python scripts/verify_reproducibility.py` |

## 许可

Apache License 2.0（见 `LICENSE`）。含专利授权，适合基础设施使用。