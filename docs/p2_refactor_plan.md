# P2 代码结构重构执行方案

创建时间: 2026-11-03
状态: **初审通过，待执行**（3 必须补 + 4 建议补已落实）
前置: B3 决策 #5 会签通过，B2 决策 #6 已实施，M4 通过

## 0. 重构目标

将 src/coordmatch/ 目录结构从"代码散落顶层"归位为框架 v1.2 §7 的 L0-L5 分层结构。**纯目录移动 + import 路径更新，不涉及逻辑变更。**

## 1. 当前结构问题

```
src/coordmatch/
├── core/              # L0 ✅
├── primitives/        # L1 ✅ 但缺 normalize/
├── normalize/         # L1 ❌ 游离，应在 primitives/ 下
├── storage/           # L2 ✅
├── engine/            # L3 ❌ 空壳（只有 __init__.py）
├── matcher/           # L3 ❌ 6 文件，应在 engine/ 下
├── pipeline/          # L3+L4 混合 ❌ indexer/parser/segmenter（L3）+ cli（L4）
├── api/               # L4 ❌ 3 文件，应在 service/ 下
├── service/           # L4 ❌ 空壳（只有 __init__.py）
└── integration/       # L5 ❌ 空壳（只有 __init__.py）
```

## 2. 文件映射表（文件级）

**执行前先创建目标目录及 `__init__.py`**：
- `primitives/normalizer/`（含 `__init__.py`，docstring 从 `normalize/__init__.py` 移入）
- `service/api/`（含空 `__init__.py`）
- `service/cli/`（含空 `__init__.py`）

### 2.1 L1 归位：normalize/ → primitives/normalizer/

**目录名变化**：`normalize` → `normalizer`（与类名 `Normalizer` 一致，primitives/ 下用名词）。

| 当前路径 | 目标路径 | 操作 |
|---------|---------|------|
| `normalize/normalizer.py` | `primitives/normalizer/normalizer.py` | 移动 |
| `normalize/offset_map.py` | `primitives/normalizer/offset_map.py` | 移动 |
| `normalize/__init__.py` | `primitives/normalizer/__init__.py` | 移动（docstring 保留） |

移动后删除 `normalize/` 空目录。

### 2.2 L3 归位：matcher/ + pipeline/（部分）→ engine/

engine/ 下直接放文件，不用 engine/matcher/ 子目录（框架 v1.2 §7 是前者，L3 文件数适中，子目录过度分层）。

| 当前路径 | 目标路径 | 操作 | 说明 |
|---------|---------|------|------|
| `matcher/bloom_index.py` | `engine/bloom_index.py` | 移动 | |
| `matcher/inverted_index.py` | `engine/inverted_index.py` | 移动 | |
| `matcher/trie_index.py` | `engine/trie_index.py` | 移动 | |
| `matcher/recall.py` | `engine/matcher.py` | 移动+重命名 | recall 是核心匹配逻辑，归位为 engine/matcher.py |
| `matcher/rerank.py` | `engine/reranker.py` | 移动+重命名 | 与框架 §7 命名一致（reranker.py） |
| `matcher/permission.py` | `engine/permission.py` | 移动 | |
| `pipeline/indexer.py` | `engine/indexer.py` | 移动 | 引擎逻辑（L3） |
| `pipeline/parser.py` | `engine/parser.py` | 移动 | 引擎逻辑（L3） |
| `pipeline/segmenter.py` | `engine/segmenter.py` | 移动 | 引擎逻辑（L3） |

移动后删除 `matcher/` 空目录。

### 2.3 L4 归位：api/ + pipeline/cli.py → service/

| 当前路径 | 目标路径 | 操作 | 说明 |
|---------|---------|------|------|
| `api/app.py` | `service/api/app.py` | 移动 | |
| `api/match.py` | `service/api/match.py` | 移动 | |
| `api/bm25_adapter.py` | `service/api/bm25_adapter.py` | 移动 | |
| `pipeline/cli.py` | `service/cli/cli.py` | 移动 | 命令行入口（L4） |

移动后删除 `api/` 和 `pipeline/` 空目录。

### 2.4 L5：integration/

`integration/` 当前是空壳。M6 公开化时补 `sdk_python.py` / `sdk_http.py`。本次重构不补内容，仅确认 `__init__.py` 存在。

### 2.5 不动的目录

| 目录 | 层 | 原因 |
|------|---|------|
| `core/` | L0 | 已就位，且不 import 旧路径（Step 0 扫描确认） |
| `primitives/`（除加 normalizer/） | L1 | 已就位 |
| `storage/` | L2 | 已就位，且不 import 旧路径（Step 0 扫描确认） |

### 2.6 __init__.py 处理

| 文件 | 当前内容 | 处理 |
|------|---------|------|
| `matcher/__init__.py` | 空（0 行） | 随目录删除 |
| `normalize/__init__.py` | docstring（14 行，无 re-export） | docstring 移到 `primitives/normalizer/__init__.py`，原文件随目录删除 |
| `api/__init__.py` | 空（0 行） | 随目录删除 |
| `pipeline/__init__.py` | docstring（5 行，无 re-export） | 拆分后无对应目录，docstring 不保留，随目录删除 |
| `coordmatch/__init__.py` | `__version__ = "0.1.0"`（无 re-export） | 不动 |

**结论**：4 个 __init__.py 均无 re-export，处理简单——2 个空文件随目录删除，1 个 docstring 移到新位置，1 个 docstring 丢弃。

## 3. pipeline 归类决策

`pipeline/` 是 L3+L4 混合目录，不能整体移到 service/cli/（会把 L3 塞进 L4）。

| 文件 | 归类 | 理由 |
|------|------|------|
| `pipeline/indexer.py` | **engine/**（L3） | 索引构建是引擎逻辑 |
| `pipeline/parser.py` | **engine/**（L3） | 文本解析是引擎逻辑 |
| `pipeline/segmenter.py` | **engine/**（L3） | 分词是引擎逻辑 |
| `pipeline/cli.py` | **service/cli/**（L4） | 命令行入口是服务层 |

拆分后 `pipeline/` 目录删除。

## 4. 旧路径兼容

**当前未发布**（pyproject.toml version = "0.1.0"，M6 才首次发布）。

- **不做 stub**，直接改 import 路径
- `tests/` 的 import 同步更新（16 处，必须做）
- `scripts/` 的 import 同步更新（77 处，必须做）
- `docs/` 中的代码示例同步更新（如有）

## 5. import 路径变更清单

### 5.1 包内文件级 import（src/coordmatch/ 内部）

| 旧 import | 新 import |
|-----------|-----------|
| `from coordmatch.normalize.normalizer import ...` | `from coordmatch.primitives.normalizer.normalizer import ...` |
| `from coordmatch.normalize.offset_map import ...` | `from coordmatch.primitives.normalizer.offset_map import ...` |
| `from coordmatch.matcher.bloom_index import ...` | `from coordmatch.engine.bloom_index import ...` |
| `from coordmatch.matcher.inverted_index import ...` | `from coordmatch.engine.inverted_index import ...` |
| `from coordmatch.matcher.trie_index import ...` | `from coordmatch.engine.trie_index import ...` |
| `from coordmatch.matcher.recall import ...` | `from coordmatch.engine.matcher import ...` |
| `from coordmatch.matcher.rerank import ...` | `from coordmatch.engine.reranker import ...` |
| `from coordmatch.matcher.permission import ...` | `from coordmatch.engine.permission import ...` |
| `from coordmatch.pipeline.indexer import ...` | `from coordmatch.engine.indexer import ...` |
| `from coordmatch.pipeline.parser import ...` | `from coordmatch.engine.parser import ...` |
| `from coordmatch.pipeline.segmenter import ...` | `from coordmatch.engine.segmenter import ...` |
| `from coordmatch.pipeline.cli import ...` | `from coordmatch.service.cli.cli import ...` |
| `from coordmatch.api.app import ...` | `from coordmatch.service.api.app import ...` |
| `from coordmatch.api.match import ...` | `from coordmatch.service.api.match import ...` |
| `from coordmatch.api.bm25_adapter import ...` | `from coordmatch.service.api.bm25_adapter import ...` |

### 5.2 包级 import（__init__.py re-export）

4 个 __init__.py 均无 re-export（§2.6 确认），**无包级 import 需要更新**。

### 5.3 scripts/ import（77 处，~20 个脚本）

主要模式（完整清单见 Step 0 扫描结果）：
- `from coordmatch.normalize.normalizer import Normalizer` → `from coordmatch.primitives.normalizer.normalizer import Normalizer`
- `from coordmatch.pipeline.indexer import Indexer` → `from coordmatch.engine.indexer import Indexer`
- `from coordmatch.api.match import MatchEngine` → `from coordmatch.service.api.match import MatchEngine`
- `from coordmatch.matcher.permission import UserContext` → `from coordmatch.engine.permission import UserContext`
- `from coordmatch.matcher.recall import ...` → `from coordmatch.engine.matcher import ...`
- `from coordmatch.matcher.rerank import ...` → `from coordmatch.engine.reranker import ...`
- `from coordmatch.api.app import create_app` → `from coordmatch.service.api.app import create_app`

### 5.4 tests/ import（16 处）

| 测试文件 | 旧 import | 新 import |
|---------|-----------|-----------|
| `test_bm25_routing.py` | `pipeline.cli`, `api.match`, `api.bm25_adapter`, `matcher.permission` | `service.cli.cli`, `service.api.match`, `service.api.bm25_adapter`, `engine.permission` |
| `test_api.py` | `pipeline.cli`, `api.match`, `api.app`, `matcher.permission` | `service.cli.cli`, `service.api.match`, `service.api.app`, `engine.permission` |
| `test_pipeline_e2e.py` | `pipeline.cli` | `service.cli.cli` |
| `test_normalize.py` | `normalize.normalizer`, `normalize.offset_map` | `primitives.normalizer.normalizer`, `primitives.normalizer.offset_map` |
| `test_permission.py` | `matcher.permission` | `engine.permission` |
| `test_recall.py` | `matcher.trie_index`, `matcher.bloom_index`, `matcher.recall` | `engine.trie_index`, `engine.bloom_index`, `engine.matcher` |
| `test_rerank.py` | `matcher.rerank` | `engine.reranker` |

## 6. 测试文件归位

当前 tests/ 结构：
```
tests/
├── integration/    # test_bm25_routing, test_api, test_pipeline_e2e
├── consistency/    # test_normalize, test_cache_config, test_rerank, test_recall, test_permission, test_encoder, test_sphere_code
└── __init__.py
```

**本次只改 import，不重组目录**。测试目录按层重组（core/, primitives/, engine/, service/）记录为后续优化，不阻塞 P2。

理由：测试目录重组是体验优化，不影响代码功能。本次重构的核心是 src/ 归位，测试只要 import 正确、全量通过即可。

## 7. 执行顺序（按 L0→L5，方案 A：每步同改 tests/ import）

每步完成后跑全量 pytest，确认无回归后 commit。Step 1-3 每步同时改 tests/ 的 import，确保全量 pytest 能过。

### Step 0：扫描跨层 import + 确认前置（30 分钟）

- grep `core/` 和 `storage/` 是否 import 旧路径 → **已扫描：无跨层依赖**
- 确认 4 个 __init__.py 无 re-export → **已确认**
- grep `scripts/` import → **已扫描：77 处**
- 创建目标目录：`primitives/normalizer/`、`service/api/`、`service/cli/`

### Step 1-L5 + 收尾

| 步骤 | 内容 | 预计时间 | commit 信息 |
|------|------|---------|------------|
| 1 | L1：normalize/ → primitives/normalizer/ + src/ import + tests/ 涉及 normalize 的 import | 1.5 小时 | `refactor(L1): move normalize/ → primitives/normalizer/` |
| 2 | L3：matcher/ + pipeline/（indexer/parser/segmenter）→ engine/ + src/ import + tests/ 涉及 matcher/pipeline 的 import | 3 小时 | `refactor(L3): move matcher/+pipeline/ → engine/` |
| 3 | L4：api/ → service/api/ + pipeline/cli.py → service/cli/ + src/ import + tests/ 涉及 api 的 import | 2 小时 | `refactor(L4): move api/+pipeline/cli → service/` |
| 4 | L5：确认 integration/__init__.py | 0.5 小时 | （不 commit，无变更） |
| 5 | scripts/ import 更新 + 全量 pytest | 1 小时 | `refactor: update scripts/ imports for L0-L5 layout` |
| 6 | 删除空目录 + grep 验证 | 0.5 小时 | `refactor: remove empty dirs after L0-L5归位` |

**合计约 8.5 小时**（1 个工作日）。

**commit 信息规范**：写清楚移了哪些文件、改了哪些 import。每层一个 commit，不混层。

## 8. 验证标准

- ✅ 全量 pytest 通过（预期 348 passed, 27 skipped）
- ✅ 无残留旧 import（grep 验证，精确正则）：
  ```
  grep -rnE "from coordmatch\.(matcher|normalize|pipeline|api)\." src/ tests/ scripts/
  ```
  预期 0 匹配。
- ✅ 目录结构符合框架 v1.2 §7
- ✅ engine/ 和 service/ 不再是空壳

## 9. 铁律

1. **纯目录移动 + import 更新，不改逻辑**
2. **每步跑全量 pytest，绿了才 commit**
3. **重构期间冻结功能变更**——看到不好的代码，留到重构后的独立 PR
4. **不补 L5 内容**（sdk_python/sdk_http 留到 M6）
5. **不重组 tests/ 目录**（只改 import，目录重组记录为后续优化）
6. **不建 engine/matcher/ 子目录**（engine/ 下直接放文件，框架 §7 是前者）
7. **某层测试失败立即回滚该层**，不要"继续下一层最后一起修"