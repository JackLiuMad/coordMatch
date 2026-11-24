# coordinate_spec.md（T0 冻结 · 球面码部分）

**版本**: T0 冻结 v1.1（球面码部分 + 实际 n，2026-11-02）
**状态**: 球面码部分已冻结（T0-1c PoC go，T0-1b 实际 n 复跑 go）
**依据**: 方案 v1.9 §5.1.1 + 附录 A + B3 决策（failed_decision_log.md #1）

---

## 1. 距离语义定位（冻结，R8）

S 段的距离语义是**层级归属相似度**，不是**连续语义距离**。

偏序（同叶 > 同小类 > 同中类 > 同大类 > 跨大类）成立即可，**不强求相邻类别的距离更小**。

不用：二进制/格雷码（相邻不连续）、低维嵌入（需训练违背确定性）。

## 2. 语义树层级与球面码 n 动态（方案 D）

```
根 → L1 大类 → L2 中类 → L3 小类 → L4 叶
```

**球面码 n 动态等于实际类别数**（方案 D，v1.8 修正 J1）：

| 层 | 坐标维度 | n（生成点数） | 编码方式 |
|---|---|---|---|
| L1 | 16 维 one-hot | 实际 L1 类别数（当前=12，≤16，溢出 hash(cls)%16） | one-hot |
| L2 | 8 维球面码 | 实际 L2 类别数（当前=95，不固定 256） | Halton+Box-Muller+归一化 |
| L3 | 6 维球面码 | 实际 L3 类别数（当前=1425，不固定 1296） | Halton+Box-Muller+归一化 |
| L4 | 2 维圆周 | 每个 L3 下的实际叶节点数（当前 max=180，无硬上限，B4 决策） | 解析解 θ_i=2π·i/n |

坐标 32 维分配不变：L1(16) + L2(8) + L3(6) + L4(2) = 32。
只有"生成多少点"由实际类别数决定，不由 ID 容量决定。

## 3. 层权重表（冻结）

| 层 | 权重 |
|---|---|
| L1 | 0.5 |
| L2 | 0.3 |
| L3 | 0.15 |
| L4 | 0.05 |

## 4. 球面码锁实现（附录 A，R5/R7）

**L4（2 维圆周）解析解**（附录 A5）：
```
theta_i = 2 * pi * i / n,  i = 0, 1, ..., n-1
x_i = cos(theta_i),  y_i = sin(theta_i)
pi 统一来源: math.pi
```

**L2/L3（高维）Halton + Box-Muller + 归一化**：
```
def sphere_code(d, n):
    if d == 2:
        # L4 解析解（标准循环 + math，保证 bit-level 一致）
        ...
    bases = [2,3,5,7,11,13,17,19][:d]   # 附录 A1
    pts = halton_sequence(d, n, bases)   # 附录 A2，float64 内部
    norms = box_muller(pts)              # 附录 A3，math 函数
    return normalize_to_sphere(norms)    # 附录 A4，float32 输出
```

**bit-level 一致约束**（R6）：
- 同一软硬件环境重跑 bit-level 一致
- 跨环境（x86 vs ARM）float32 数值差异 < 1e-6

**实现约束**：
- 必须按附录 A 伪代码逐行翻译，不得改变运算顺序
- 不得用 numpy 向量化替代标准循环（除非结果 bit-level 一致）
- 不得用 scipy 替代自实现（R7）
- numpy 位压缩必须显式 ascontiguousarray（附录 A8）

## 5. 各层误差验收（B3 决策后，新指标）

**主指标**（B3 决策 #1，2026-11-02）：
```
波动 = std(最近邻距离) / mean(最近邻距离)   （最近邻距离变异系数 CV）
```
最近邻距离 = 每个点到其最近邻点的距离。CV 衡量点分布均匀性：完美均匀→CV=0，CV 大表示聚集。

**上限**（由 PoC 实测反推，T0-1b 实际 n 复跑校准，2026-11-02）：

| 层 | 实际 n | 实测 CV | 建议上限 | 当前状态 |
|---|---|---|---|---|
| L2 | 95 | 14.09% | 21.14% | pass |
| L3 | 1425 | 18.97% | 28.45% | pass |
| L4 | 180 | 0.00%（解析解） | 0.00%（解析解数学确定） | pass |

**分档判定**：
- 实测 ≤ 上限：`status='pass'`
- 1-2 倍上限：`status='warning'`，需给出"不影响 P3"的定性分析
- ≥ 2 倍上限：`status='failed'`，按附录 B 决策门处理

T0-1c（PoC）先实测，T2 冻结后复测确认。写入 `space_version.sphere_errors`。

## 6. L4 叶节点软约束 + 低频定义（B4 决策修正，2026-11-02）

每个 L3 小类下叶节点数：
- ≤ 20：正常编码
- > 20：正常编码，记录 info 日志（供 T1 后分析是否需优化）

**L4 球面码解析解能处理任意 n**（CV=0，完美均匀），L4 不进 ID，故叶节点数**无硬上限**，直接用实际 n 编码。

**原设计"硬上限 50 / >50 整体 UNCOVERED"已废弃**（B4 决策）：
- 原因：数据源 L4_max=180 是客观情况，UNCOVERED 会丢失语义信息
- L4 不进 ID，叶节点数多不影响 ID 碰撞
- 球面码解析解 n=180 时最近邻距离 2π/180≈0.035，分辨率足够

**合并策略**（可选优化，T1 后视性能决定）：
- 若叶节点数极大导致坐标分辨率不足或性能问题，可合并低频叶节点
- 低频定义：叶节点下字频总和（基于 char_frequency.csv）
- 合并到字频总和最接近的兄弟叶节点（若并列取语义树深度相同的）
- 合并日志：`merged_leaf_id → target_leaf_id, merge_reason`

**兜底**（v1.9）：若 char_frequency.csv 不可得，退化为"按叶节点字数排序，合并最少字的叶"，spec 标记"低频判定降级"。

## 7. L1 溢出哈希函数

实际 L1 类别数 > 16 时：`hash(cls) % 16` 映射到 16 维 one-hot。

## 8. ID S 段字符数决策规则（T0-1b 后已冻结）

T0-1b 采集统计结果：actual_L3 = 1425 > 1296，故：
- **S 段 6 字符**（粗类1+中类2+细类3），SEG_OFFSETS S=(7,13)，**ID 总长 21**

坐标 32 维与 ID 字符数解耦。

---

## 附录 A：8 项实现细节（伪代码级别，T0 冻结）

### A1. Halton 基数固定

- L2 用 `[2,3,5,7,11,13,17,19]`（前 8 个）
- L3 用 `[2,3,5,7,11,13]`（前 6 个）
- B2 扩维 L3 到 7 维：`[2,3,5,7,11,13,17]`（前 7 个）
- 不允许"取前 d 个"模糊表述，明文列出

### A2. Halton 序列完整伪代码

```python
def halton_sequence(dim, n, bases):
    points = zeros((n, dim))  # float64
    for i in range(n):
        for j in range(dim):
            f = 1.0
            r = 0.0
            idx = i + 1  # 从1开始
            while idx > 0:
                f = f / bases[j]
                r = r + f * (idx % bases[j])
                idx = idx // bases[j]
            points[i][j] = r
    return points
```

float64 内部运算，最后转 float32；除法/加法顺序不能变。

### A3. Box-Muller 完整伪代码

```python
def box_muller(halton_pts):
    n, dim = halton_pts.shape
    result = zeros((n, dim))
    for i in range(n):
        for j in range(0, dim, 2):
            if j + 1 >= dim:
                # 奇数维最后一维特殊处理
                u1 = max(halton_pts[i][j], 1e-10)
                result[i][j] = sqrt(-2.0 * log(u1)) * cos(2.0 * pi * halton_pts[i][0])
            else:
                u1 = max(halton_pts[i][j], 1e-10)
                u2 = halton_pts[i][j+1]
                r = sqrt(-2.0 * log(u1))
                theta = 2.0 * pi * u2
                result[i][j] = r * cos(theta)
                result[i][j+1] = r * sin(theta)
    return result
```

log/sqrt/cos/sin 统一用 math；pi 统一 math.pi。

### A4. 归一化伪代码

```python
def normalize_to_sphere(norms):
    row_norms = sqrt(sum(norms**2, axis=1, keepdims=True))
    row_norms = where(row_norms < 1e-10, 1.0, row_norms)
    return norms / row_norms
```

### A5. L4 解析解

```
theta_i = 2 * pi * i / n,  i = 0..n-1
x_i = cos(theta_i),  y_i = sin(theta_i)
pi 用 math.pi
```

### A6. 球面码生成时的 n 值

- L1: n = len(unique(L1_classes))
- L2: n = len(unique(L2_classes))
- L3: n = len(unique(L3_classes))
- L4: n = 每个 L3 下的 unique(L4_classes)，逐个 L3 计算
- n 由 T0-1b 的 semantic_tree_stats.json 确定，写入 space_version
- T0-1b 已完成：L1=12, L2=95, L3=1425, L4_max=180（见 docs/semantic_tree_stats.json）

### A7. char_frequency.csv 来源与格式

- 来源：优先《现代汉语语料库字频表》；兜底 GB13000 字频；再兜底开源字频表（如 Jun Da）
- 格式：`char,frequency`
- 用途：L4 叶节点低频判定
- 兜底：若不可得，L4 低频合并退化为"按叶节点字数排序"

### A8. numpy 位压缩连续性

```python
packed = np.packbits(bits.reshape(32, 32), axis=1)
packed = np.ascontiguousarray(packed)  # 必须显式
uint32_arr = packed.view(np.uint32).flatten()
```