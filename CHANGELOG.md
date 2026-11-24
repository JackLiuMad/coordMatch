# Changelog

本文件记录 coordmatch 的版本变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/)，版本号遵循 [Semantic Versioning](https://semver.org/)。

## [1.0.0] - 2026-11-04 (M5 完成，待 M6 发布)

### 破坏性变更

- **默认存储后端从 Parquet/PG 改为 SQLite**（决策 #7，见 `docs/failed_decision_log.md`）
  - **影响**：从 0.x 升级到 1.0 的部署，若未显式指定后端，将默认使用 SQLite
  - **迁移**：现有 Parquet/PG 部署需显式指定后端（`backend="parquet"` 或 `backend="postgres"`）
  - **理由**：SQLite 是 Python 标准库自带，零依赖，符合公开模块"开箱即用"原则
  - **生产建议**：M6 实测后补充 SQLite vs PG 性能对比，若 SQLite P99 > 200ms 则 README 标注"生产建议 PG"

### 新增

- **M5 接口抽象化改造**：8 个接口（L1 抽 3 + L2 抽 5）+ 39 个契约测试
  - L1 接口：`NormalizerInterface`、`DistanceFunctionInterface`、`SphereCodeGeneratorInterface`
  - L2 接口：`EntryStoreInterface`、`InvertedIndexInterface`、`BloomIndexInterface`、`SeqStoreInterface`、`CoordinateStoreInterface`
  - 所有参考实现基于 SQLite，旧名保留为别名/裸函数，现有代码零改动
- **coordmatch-data 独立包**（v1.0.0）：10 个核心数据文件移入独立包
  - `coordmatch-data/src/coordmatch_data/data/`：char_coordinate.csv、char_features.csv、char_id_map.csv 等
  - `core/config.py` 新增 `get_data_dir()` 函数，优先 coordmatch-data 包
- **P2 代码结构重构**：L0-L5 六层目录结构就位
  - core/(L0) → primitives/(L1) → storage/(L2) → engine/(L3) → service/(L4) → integration/(L5)

### 变更

- `pyproject.toml` 版本升至 1.0.0
- `Store` 上帝类拆分为 3 个 SQLite 参考实现 + Store 门面（向后兼容）
- `NormalizeResult` 从 normalizer.py 提升到 interfaces.py（解决循环导入）

### 文档

- `docs/m5_interface_list.md`：接口清单 + 3 个架构点澄清（参考实现 vs 默认实现、SeqStore/CoordinateStore 定位、Store 门面映射）
- `docs/failed_decision_log.md`：决策 #7（默认后端变更）
- 框架 §F6 表述更新：默认 SQLite，M6 补 Parquet/PG 作为生产选项

## [0.x] - 2026-10 ~ 2026-11 (M1-M4 内部版)

- M1-M4 按 v1.9 方案实现内部版
- 默认后端 Parquet/PG（F6 原规划）
- P3 检索召回验收通过
- P4 改为可选验证（决策 #5）
- cross_entry 场景走 BM25 路由（决策 #6）