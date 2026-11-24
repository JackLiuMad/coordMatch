# M5 抽象化改造：接口清单确认

**日期**: 2026-11-03
**状态**: ✅ 用户已确认

## 确认结果：8 个接口（L1 抽 3 + L2 抽 5）

每个接口候选逐个判断"用户可替换"的明确场景：
- **抽**：有明确的用户替换场景，且替换不影响坐标空间定义（数据兼容性）
- **不抽**：换组件 = 换坐标空间 = 数据不兼容，或内部专用无替换意义

## 二、L1 Primitives 接口判断（6 个候选 → 抽 2 个）

| # | 接口候选 | 当前实现 | 用户替换场景 | 判断 | 理据 |
|---|---------|---------|-------------|------|------|
| 1 | `Normalizer` | `Normalizer`（OpenCC 繁简/全半角/异体/标点） | 行业术语规范器、保留标点、英文规范 | **抽** | 预处理阶段，不影响坐标空间定义。用户替换自负其责 |
| 2 | `SphereCodeGenerator` | `sphere_code()` 裸函数（Halton + Box-Muller） | 路径2 换算法、用户自研 | **不抽** | 换球面码 = 换坐标空间 = 数据不兼容。附录 A2 锁实现 |
| 3 | `FeatureEncoder` | `FeatureEncoder`（G/P/R/S 特征编码） | 行业特殊特征 | **不抽** | 换特征 = 换坐标空间 = 数据不兼容。特征定义冻结于 coordinate_spec.md |
| 4 | `IdEncoder` | `IdEncoder`（六段式 21 字符 ID） | 自定义 ID 格式 | **不抽** | ID 格式冻结于 id_spec.md §2，换 = 全系统 ID 不兼容 |
| 5 | `DistanceFunction` | `euclidean()`/`cosine()` 裸函数 | 分块加权、不同度量 | **抽** | 精排度量，不影响坐标空间定义。用户可自定义距离计算 |
| 6 | `Tokenizer` | `CharTokenizer`（按字不按词） | jieba/BPE 分词 | **不抽** | "字级"是项目核心定位，换 tokenizer = 换项目定位 |

### L1 不进接口的内部模块

| 模块 | 理由 |
|------|------|
| `halton.halton_sequence` | sphere_code 内部依赖，附录 A2 锁实现 |
| `normalizer.offset_map` | Normalizer 输出数据结构，无多种实现可能性 |

## 三、L2 Storage 接口判断（6 个候选 → 抽 5 个）

| # | 接口候选 | 框架默认实现 | 当前实现 | 用户替换场景 | 判断 | 理据 |
|---|---------|-------------|---------|-------------|------|------|
| 1 | `CoordinateStore` | `ParquetCoordinateStore` | CSV 文件 + sha256 校验 | Parquet/SQLite/S3 | **抽** | 典型存储扩展点，M6 公开化时用户可能用不同存储后端 |
| 2 | `EntryStore` | `PostgresEntryStore` | `Store.insert_kb_entry`/`get_kb_entry` | PG/SQLite/DuckDB | **抽** | 典型存储扩展点 |
| 3 | `InvertedIndex` | `PostgresInvertedIndex` | `Store.insert_seg_inverted` | PG/SQLite | **抽** | 典型存储扩展点 |
| 4 | `BloomIndex` | `InMemoryBloomIndex` | `ngram_signature` 表 + `entry_char_set` 表 | 内存/Redis | **抽** | 典型存储扩展点 |
| 5 | `SeqStore` | `ParquetSeqStore` | `kb_entry.coord_seq_ref` 字段 | Parquet/SQLite | **抽** | 典型存储扩展点 |
| 6 | `ManifestStore` | `JsonManifestStore` | `Store.insert_version_manifest` + `startup_check` | — | **不抽** | 内部一致性校验，G5 修正明确不进扩展点 |

### L2 不进接口的内部模块

| 模块 | 理由 |
|------|------|
| `storage/schema.py` | SQLite 建表脚本，默认实现内部细节 |
| `storage/cache_config.py` | SQLite 缓存配置，默认实现内部细节 |
| `storage/startup_check.py` | 归入 ManifestStore 内部，不对外暴露 |

## 四、最终接口清单（7 个）

### L1 接口（2 个）

1. **`NormalizerInterface`** — 文本规范化接口
   - 参考实现：`OpenCCNormalizerReference`（当前 `Normalizer` 重命名）
   - 方法：`normalize(text: str) -> NormalizeResult`

2. **`DistanceFunctionInterface`** — 距离度量接口
   - 参考实现：`EuclideanDistanceReference`、`CosineDistanceReference`（当前 `euclidean()`/`cosine()` 包装为类）
   - 方法：`distance(a: ndarray, b: ndarray, dim: int) -> float`

### L2 接口（5 个）

3. **`CoordinateStoreInterface`** — 字级坐标/特征/ID 映射存储
   - 参考实现：`SqliteCoordinateStore`（当前 CSV + sha256 包装）
   - 方法：`get(char) -> CharCoordinate`、`bulk_get(chars) -> dict`、`get_version() -> SpaceVersion`

4. **`EntryStoreInterface`** — 知识库条目元数据 + id_sequence
   - 参考实现：`SqliteEntryStore`（从 `Store` 拆出）
   - 方法：`get(entry_id) -> Entry`、`search_by_kb(kb_id, filters) -> list`、`write(entry) -> None`

5. **`InvertedIndexInterface`** — 分段倒排
   - 参考实现：`SqliteInvertedIndex`（从 `Store` 拆出）
   - 方法：`insert_seg_inverted(...)`、`search(...)`

6. **`BloomIndexInterface`** — 内存布隆 + 位置桶
   - 参考实现：`InMemoryBloomIndex`（当前 `ngram_signature` 表包装）
   - 方法：`build_from_entries(...)`、`query(...)`

7. **`SeqStoreInterface`** — 条目坐标序列（分片）
   - 参考实现：`SqliteSeqStore`（当前 `coord_seq_ref` 字段包装）
   - 方法：`get(entry_id) -> CoordinateSequence`、`write(entry_id, seq) -> None`

## 五、不抽的 4 个 L1 候选的理据详述

### 5.1 SphereCodeGenerator
球面码生成算法（Halton + Box-Muller + L4 解析解）是坐标空间定义的一部分。
- 换算法 → 每个字的坐标都变 → 所有已索引数据失效
- 附录 A2 已锁实现（运算顺序不可变）
- 路径2 是未来扩展，当前不做
- **结论**：用户替换 = 重新生成全部数据，无实际意义

### 5.2 FeatureEncoder
G/P/R/S 四段特征编码是坐标空间定义的一部分。
- 换特征 → 每个字的坐标都变 → 所有已索引数据失效
- 特征定义冻结于 coordinate_spec.md
- **结论**：用户替换 = 重新生成全部数据，无实际意义

### 5.3 IdEncoder
六段式 21 字符 ID 是系统全局标识。
- 换 ID 格式 → 所有已存储的 ID 都不兼容
- ID 格式冻结于 id_spec.md §2（T0-1b 冻结）
- **结论**：用户替换 = 全系统不兼容，无实际意义

### 5.4 Tokenizer
"字级语义空间坐标匹配"是项目核心定位。
- 换 tokenizer（如 jieba 词级）→ 不再是"字级"语义空间
- 路径1 的全部设计（字级坐标、字级 ID、字级召回）都基于"字级"
- **结论**：换 tokenizer = 换项目定位，如果用户要词级匹配，应该用另一个项目

## 六、执行计划（3 步）

| Step | 内容 | 接口数 | 预估 |
|------|------|--------|------|
| 1 | L1 接口抽象 + 契约测试 | 2 个 | 1-2 天 |
| 2 | L2 接口抽象 + 契约测试 | 5 个 | 1-2 天 |
| 3 | coordmatch-data 独立 + pyproject.toml 升 1.0.0 | — | 1 天 |

每步跑全量测试 + commit，不混步。

## 七、待确认问题

1. **L1 只抽 2 个是否太少？** 核心理据是"换坐标空间 = 数据不兼容"。如果用户认为未来可能有"路径2"需要换球面码/特征编码，可以预留接口但不实现。
2. **L2 Store 拆分粒度**：当前 `Store` 是上帝类，拆成 5 个独立接口 + 1 个 ManifestStore 内部类，是否合适？
3. **`DistanceFunction` 包装为类**：当前 `euclidean()`/`cosine()` 是裸函数，包装为类会改变调用方式。是否接受？
## 八、参考实现 vs 默认实现（决策 #7 澄清）

**日期**: 2026-11-04
**触发**: 用户提出"参考实现全部是 Sqlite，Parquet/PG 的定位"疑问

### 8.1 两个概念的区分

| 概念 | 定义 | 本项目选择 |
|------|------|-----------|
| **参考实现** | 与接口绑定，用于契约测试，验证接口语义正确性 | SQLite（所有 8 个接口） |
| **默认实现** | 用户不显式指定后端时使用的实现 | SQLite（= 参考实现） |

**决策 #7**（见 `docs/failed_decision_log.md`）：默认存储后端从 Parquet/PG 改为 SQLite。理由：
- SQLite 是 Python 标准库自带，零依赖，符合公开模块"开箱即用"原则
- 参考实现 = 默认实现，契约测试即用户路径，最简
- 生产性能由"显式指定 Parquet/PG"解决

### 8.2 F6 原规划与变更

框架 F6 原规划"阶段一只 PG，M6 补 SQLite"被推翻。新规划：
- **默认**：SQLite（开箱即用，零依赖）
- **M6 补**：Parquet/PG 作为生产选项（显式指定）
- **M6 补**：迁移脚本（Parquet/PG ↔ SQLite）
- **M6 补**：性能对比文档（SQLite vs PG 的 P50/P99/索引时间）

### 8.3 3 个代价处理

1. **现有 Parquet/PG 部署兼容性**：CHANGELOG 记录 1.0 破坏性变更，README 写升级指南，M6 提供迁移脚本
2. **SQLite P99 性能实测**：M6 第一周实测 10 万条目 P50/P99，若 > 200ms 则 README 标注"生产建议 PG"
3. **F6 规划正式化**：决策 #7 + 框架 §F6 更新 + CHANGELOG + M6 任务清单（均已完成）

## 九、SeqStore / CoordinateStore 现有实现定位（澄清）

**日期**: 2026-11-04
**触发**: 用户提出"SeqStore/CoordinateStore 的'M6 实现'——现有实现在哪"疑问

接口清单写"SeqStoreInterface → M6 实现"和"CoordinateStoreInterface → M6 独立实现"，但当前系统已有实现。准确表述如下：

### 9.1 CoordinateStore（字级坐标/特征/ID 映射）

| 维度 | 现状 | M6 目标 |
|------|------|---------|
| **数据位置** | `coordmatch-data/src/coordmatch_data/data/` 包内 CSV 文件（char_coordinate.csv、char_features.csv、char_id_map.csv） | 不变 |
| **加载方式** | `MatchEngine._load_char_data(data_dir)` 直接读 CSV（`service/api/match.py:63`） | 包装为 `SqliteCoordinateStore` 实现 `CoordinateStoreInterface` |
| **接口实现** | ❌ 未实现接口，直接文件读取 | ✅ 实现接口，通过 `get_coordinate(char)` / `get_id(char)` 访问 |
| **准确表述** | "当前实现：CSV 文件 + 直接加载，未实现接口" | "M6 包装为接口实现" |

### 9.2 SeqStore（条目坐标序列）

| 维度 | 现状 | M6 目标 |
|------|------|---------|
| **数据位置** | `kb_entry` 表的 `id_sequence` 字段（JSON 数组） | 可选拆为独立表/独立存储 |
| **访问方式** | 通过 `EntryStore.insert_kb_entry` / `get_kb_entry` 读写（嵌入 EntryStore） | 包装为 `SqliteSeqStore` 实现 `SeqStoreInterface` |
| **接口实现** | ❌ 未实现接口，嵌入 EntryStore | ✅ 实现接口，通过 `get(entry_id)` / `write(entry_id, seq)` 访问 |
| **准确表述** | "当前实现：嵌入 kb_entry 表的 id_sequence 字段，通过 EntryStore 访问" | "M6 包装为接口实现" |

### 9.3 接口文档已更新

`src/coordmatch/storage/interfaces.py` 中 `SeqStoreInterface` 和 `CoordinateStoreInterface` 的 docstring 已写明当前实现状态（见 interfaces.py:101-130），与上表一致。

## 十、Store 门面与 5 个接口的映射（澄清）

**日期**: 2026-11-04
**触发**: 用户提出"Store 门面组合 3 个，与 5 个接口如何映射"疑问

### 10.1 映射关系总览

```
Store 门面（storage/store.py）
├── entry_store      → SqliteEntryStoreReference    → EntryStoreInterface      ✅ 在门面中
├── inverted_index   → SqliteInvertedIndexReference → InvertedIndexInterface   ✅ 在门面中
├── bloom_index      → SqliteBloomIndexReference    → BloomIndexInterface      ✅ 在门面中
├── [CoordinateStore]  不在门面中，MatchEngine 直接读 CSV
└── [SeqStore]         不在门面中，嵌入 EntryStore 的 id_sequence 字段
```

### 10.2 为什么只有 3 个在门面中

| 接口 | 在 Store 门面中？ | 原因 |
|------|-----------------|------|
| EntryStoreInterface | ✅ 是 | kb_entry 表是 SQLite 库内表，Store 管理连接 |
| InvertedIndexInterface | ✅ 是 | seg_inverted 表是 SQLite 库内表 |
| BloomIndexInterface | ✅ 是 | ngram_signature + entry_char_set 表是 SQLite 库内表 |
| CoordinateStoreInterface | ❌ 否 | 坐标数据是 CSV 文件（coordmatch-data 包），不在 SQLite 库内。MatchEngine 通过 `data_dir` 直接加载 |
| SeqStoreInterface | ❌ 否 | id_sequence 嵌入 kb_entry 表的 JSON 字段，通过 EntryStore 访问，无独立存储 |

### 10.3 M6 改造后的映射

M6 公开化时，5 个接口全部有独立实现：

```
MatchEngine
├── coordinate_store  → SqliteCoordinateStore       → CoordinateStoreInterface  （M6 新增）
├── entry_store       → SqliteEntryStoreReference   → EntryStoreInterface
├── inverted_index    → SqliteInvertedIndexReference → InvertedIndexInterface
├── bloom_index       → SqliteBloomIndexReference   → BloomIndexInterface
└── seq_store         → SqliteSeqStore              → SeqStoreInterface         （M6 新增）
```

M6 后 Store 门面可扩展为组合 5 个子 store，或 MatchEngine 直接持有 5 个接口引用（后者更清晰，推荐）。