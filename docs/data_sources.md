# data_sources.md（T0 冻结 · 数据源清单）

**版本**: T0 冻结 v1.0（2026-11-02）
**状态**: 已冻结（T0-1a 授权 + T0-1b 采集完成）
**依据**: 方案 v1.9 §4 + T0-1a 决策（semantic_tree_source_decision.md）

---

## 1. 数据源清单

| 数据源 | 用途 | 来源 | 格式 | 状态 | 备注 |
|---|---|---|---|---|---|
| 同义词词林 | 语义树构建（S 段根） | 用户提供（哈工大扩展版） | `编码= 词1 词2 ...`，GBK 编码 | ✓ 已获取 | date/cilin/同义词词林.txt，17817 行 |
| char_frequency | L4 叶节点低频判定 | 词林内字频兜底 | `char,frequency` CSV | ✓ 已生成 | 外部字频表不可得，方案 A7 允许兜底 |
| 多音字覆盖表 | 多音字主音覆盖 | 待 T1 构造 | `char,context,override_initial,override_final,override_tone,source` | ✗ 待 T1 | jieba + 词典 + 人工校准 |
| 繁简转换 | 文本规范化 | opencc | 开源库 | ✗ 待装 | pip 不可用，需离线安装 |
| jieba 分词 | 多音字词组抽取 | 开源库 | Python 库 | ✗ 待装 | pip 不可用，需离线安装 |
| pypinyin | 拼音标注（P 段） | 开源库 | Python 库 | ✓ 已安装 | 0.55.0，白名单模式 pip 安装 |

## 2. 同义词词林（已冻结）

**文件**: `date/cilin/同义词词林.txt`
**来源**: 用户手动提供（哈工大同义词词林扩展版）
**编码**: GB18030（非 UTF-8，脚本自动检测）
**行数**: 17817
**格式**: `Aa01A01= 人 士 人物 人士 人氏 人选`

编码结构（7 位 + 分隔符）：
- 第 1 位: 大类（L1），A-Z
- 第 2 位: 中类（L2），a-z
- 第 3-4 位: 小类（L3），01-99
- 第 5 位: 词群（L4），A-Z
- 第 6-7 位: 原子词序号，01-99
- 第 8 位: 词性标记（= 同义，# 相关，@ 仅自身）

**统计结果**（见 semantic_tree_stats.json）：
- L1 = 12 大类
- L2 = 95 中类
- L3 = 1425 小类
- L4 = 4223 词群
- L4_max_per_l3 = 180（B4 决策：无硬上限，直接用实际 n 编码）
- 覆盖单字 = 4721

## 3. char_frequency（已生成，兜底）

**文件**: `data/char_frequency.csv`
**来源**: 词林内字频兜底（外部字频表不可得）
**格式**: `char,frequency` CSV
**字数**: 4721

**兜底说明**（方案 A7 允许）：
- 优先：《现代汉语语料库字频表》（不可得）
- 次选：GB13000 字频（不可得）
- 兜底：词林内字频（当前使用）
- 影响：L4 低频合并退化为"按叶节点字数排序"，spec 标记"低频判定降级"

## 4. P 段拼音数据（已启用）

**数据源**: pypinyin 0.55.0（开源 Python 拼音库）
**安装方式**: 白名单模式 pip install（2026-11-02）
**覆盖**: 4721 字，失败字 1 个（"嗯"，无韵母）

**提取信息**:
- 声母（initial）: pypinyin.Style.INITIALS，22 种（含零声母）
- 韵母（final）: pypinyin.Style.FINALS，37 种
- 声调（tone）: pypinyin.Style.TONE3 末位数字，5 种（1-4 + 轻声 5）

**P 段 ID 映射表**（id_spec.md §4）:
- 声母分 6 类（按发音部位）: 唇音/舌尖中/舌根/舌面/翘舌+平舌/零声母
- 韵母分 6 类（按结构）: 单韵母/复韵母1/复韵母2/鼻韵母an系/鼻韵母ang系/空韵母
- IF_COMBINE: 6×6=36 → Base36 1 字符
- P[0] = IF_COMBINE(initial_class, final_class)
- P[1] = tone_code

**P 段坐标**（8 维）:
- 声母球面码: sphere_code(4, 22) → 4 维
- 韵母球面码: sphere_code(4, 37) → 4 维
- 拼接 8 维 → L2 归一化 → 乘权重 0.05

**多音字处理**: 用 pypinyin 第一个读音作为主音（方案 §5.3）
**实测结果**: 唯一 ID 从 1034（S 段-only）提升至 4371/4721

## 5. 多音字覆盖表（待 T1）

**文件**: `data/char_pinyin_override.csv`（待构造）
**来源**: jieba 分词 pinyin 词典 + 《现代汉语词典》多音字表 + 人工校准
**格式**: `char,context,override_initial,override_final,override_tone,source`
**规模**: 约 500 词组

**构造流程**：
1. 从 jieba 抽取多音字词组（约 400 组）
2. 从《现代汉语词典》补 jieba 未覆盖的多音字（约 100 组）
3. 人工校准：剔除罕见音、补行业常用音
4. 按 char 建索引，运行时按 context 子串匹配

**阻塞**: jieba 未安装（pip 不可用），需离线安装或手动构造。

## 6. 依赖库安装计划

当前环境限制：pip/直接外网不可用（Sandbox Network Error）。

| 库 | 用途 | 安装方式 | 状态 |
|---|---|---|---|
| numpy | 球面码计算 | 已预装 (2.4.1) | ✓ |
| pandas | 数据处理 | 已预装 (3.0.0) | ✓ |
| pydantic | 数据校验 | 已预装 (2.13.4) | ✓ |
| jieba | 分词/多音字 | 待离线安装 | ✗ |
| pypinyin | 拼音标注（P 段） | 开源库 | Python 库 | ✓ 已预装 (0.55.0) | 白名单模式安装 |
| opencc | 繁简转换 | 待离线安装 | ✗ |
| fastdtw | DTW 精排 | 待离线安装 | ✗ |

**离线安装方案**（待用户确认）：
1. 用户手动下载 wheel 包到本地，pip install 本地文件
2. 或用户切换到有网络的环境预装
3. 或用纯 Python 替代实现（性能降低）

## 7. 数据源变更影响

若数据源变更（如词林换版），需：
1. 重跑 build_semantic_tree.py 生成新 semantic_tree_stats.json
2. 用新 n 值复跑 sphere_poc.py 校准上限
3. 更新 coordinate_spec.md 上限表
4. 若 L3 数跨越 1296 边界，更新 id_spec.md S 段字符数
5. 重建 char_id_map.parquet（ID 格式可能变）