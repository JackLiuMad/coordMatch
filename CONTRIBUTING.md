# 贡献指南

## 开发环境设置

```bash
git clone <repo-url>
cd coordmatch
pip install -e ".[dev]"
pip install -e ../coordmatch-data
```

运行测试：

```bash
PYTHONPATH="src;coordmatch-data/src" python -m pytest --tb=short -q
```

## 提交规范

- 一个 PR 解决一个问题，不混合多个无关改动
- PR 必须通过全量测试（414+ passed）
- 新增阈值参数必须附区间扫描数据（见下文）
- 新增接口实现必须附契约测试
- 文档变更与代码变更可同一 PR

## 项目结构

```
src/coordmatch/    核心包
  core/            L0 契约与配置
  primitives/      L1 坐标空间定义
  storage/         L2 存储层（含 interfaces.py）
  engine/          L3 匹配引擎
  service/         L4 服务层
  integration/     L5 集成
coordmatch-data/   数据包（独立发布）
tests/             测试
docs/              文档
scripts/           脚本
```

## 扩展接口

8 个扩展接口（详见 `docs/m5_interface_list.md`）：

- **可替换**：Normalizer、DistanceFunction、SphereCodeGenerator、EntryStore、InvertedIndex、BloomIndex、SeqStore、CoordinateStore
- **不可替换**（换 = 换坐标空间 = 数据不兼容）：FeatureEncoder、IdEncoder、Tokenizer

新增存储后端实现时，继承对应接口，实现所有 abstract 方法，编写契约测试。

## 阈值类参数规范

**阈值类参数必须提供区间扫描数据，禁止拍脑袋。**

### 要求

1. **区间扫描**：所有阈值参数（如 Nq 阈值、Ne/Nq 剪枝阈值、布隆阈值等）必须做区间扫描，不能只测一个点就定阈值。

2. **分场景分析**：区间扫描必须按场景维度拆分，确保阈值在所有场景都不劣化。

3. **二维表格**：阈值决策必须产出二维表格（场景 × 区间），记录每个格子的准确率/指标。

4. **文档化**：阈值决策过程写入 `docs/` 目录，包含：
   - 扫描数据（二维表格）
   - 决策理由
   - 备选方案对比

### 示例

参见 `docs/dtw_threshold_2d_analysis.md`（DTW auto 阈值二维区间分析）。

### 历史教训

- auto 阈值 Nq≤15 是拍脑袋设定的，未做区间扫描，导致 P4 form_variant 7/11 精排失败（Nq=20 的查询被误用标准 DTW）。
- 经二维区间分析发现 subsequence DTW 在所有场景所有 Nq 区间都不劣化，直接改为 subsequence 更优。

## code 场景路由

code 场景（`scenario="code"`）走 BM25 适配器路由（OPT-QUAL-004），**不经过路径1 精排**，`dtw_mode`（subsequence/standard）选型对 code 场景无影响。

### 推荐做法

- code 查询一律使用 `scenario="code"`（走 BM25）
- 如确需将 code 查询走路径1（`scenario="text"`），须单独做二维区间分析验证后再启用

## cross_entry 场景路由

cross_entry 场景（极短关键词跨条目检索，查询 2-8 字符）走 BM25，**不经过路径1 精排**。

### 根因

M5 大样本（n=100）根因分析：路径1 召回率 78% vs BM25 88%（-10%），根因是路径1 的字级坐标匹配对"短关键词跨条目"场景不适用。详见 `docs/b3_signoff_p4_optional.md` §3。

### 推荐做法

- cross_entry 查询（极短关键词）走 BM25
- 路径1 适用于长查询的顺序敏感匹配（form_variant/original/contract）

## 评测集样本量规范

**效果验收的评测集，每场景样本量 ≥50 才能作为验收依据。n<50 的评测结果只能作为"方向探索"。**

**例外**：当效应量 ≥20 点且 Fisher 精确检验单侧 p<0.01 时，n=25 也可作为验收依据。该例外适用于大效应量场景（效应量足够大，小样本也能达到统计显著）。P3 的 form_variant 场景（路径1 +28 点 vs BM25，Fisher p≪0.01）适用此例外。

### 历史教训

M4 的 B3 决策 #4 基于 n=20/场景的 P4 评测（+5 点 = 1 个案例差异），M5 大样本（n=100/场景）证明是样本偏差（form_variant 从 +10% 翻转为 -1%）。n<50 的评测结果不能作为里程碑验收依据——除非满足上述例外条件（大效应量 + 统计显著）。

## dtw_mode 废弃声明

`dtw_mode='auto'` 在 1.x 保留为兼容别名（等价 subsequence，发出 DeprecationWarning），**将在 2.0.0 移除**。

请迁移到 `'subsequence'`（默认）或 `'standard'`（fallback）。