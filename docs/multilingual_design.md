# 多语言匹配方案设计文档

**版本**: v1.1  
**日期**: 2026-11-18  
**状态**: 已批准（架构师评审通过）  
**首批适配语言**: 英语（English）  

---

## 〇、架构师三条铁律（不可违反）

| 编号 | 铁律 | 说明 | 违反后果 |
|------|------|------|----------|
| **T1** | **预处理离线化** | 英文的 N-gram 计算、CMUdict 查询、WordNet 映射，绝对不允许在 index 或 match 的实时链路中执行。必须放在 Phase 2 的数据生成脚本中，跑完生成 CSV 后，核心引擎只查表。 | 实时链路性能崩溃 |
| **T2** | **Tokenizer 边界严格** | 英文分词器必须处理好连字符（`state-of-the-art`）、标点附着（`hello,` vs `hello`）、缩写（`don't`）。标点绝不能变成一个拥有独立坐标的 token。 | 召回精度下降、坐标污染 |
| **T3** | **数据包分包隔离** | `coordmatch-data-en` 必须与 `coordmatch-data-zh` 完全隔离。系统初始化时，加载中文库就只读中文表，加载英文库就只读英文表，防止哈希冲突。 | 跨语言数据污染、匹配结果错乱 |

---

## 一、设计目标与核心原则

### 1.1 目标

将 coordmatch 从中文专用扩展为多语言匹配系统，首批适配英语。保持"坐标序列 + DTW精排"的核心定位不变，使英文文本也能通过确定性坐标匹配实现 BM25 无法做到的顺序敏感、拼写容错、同音词匹配等能力。

### 1.2 核心原则

| 原则 | 说明 |
|------|------|
| **切分单元对齐** | 中文=字，英文=单词。每种语言的切分单元映射为一个坐标点，序列匹配在坐标序列上进行 |
| **四段框架不变** | G/P/R/S 四段语义不变（拼写/发音/词根/语义），各段内部特征定义按语言定制 |
| **算法层完全复用** | 球面码生成、索引结构、召回融合、DTW精排——全部语言无关，零修改复用 |
| **数据层按语言替换** | 特征提取、ID编码、归一化规则——通过 LanguageProfile 配置层切换 |
| **确定性优先** | 所有特征映射必须确定性可复现，不依赖 LLM，不依赖在线 API |
| **OOV不盲区** | 未登录词必须能通过已有特征（如字母N-gram）获得非零坐标，不允许全零盲区 |

---

## 二、总体架构

### 2.1 LanguageProfile 抽象层

引入 `LanguageProfile` 作为语言适配的核心抽象，每种语言提供一个 Profile 实例，包含该语言的全部配置参数。

```
coordmatch/
├── core/
│   ├── contract.py          # 通用常量（SEG_OFFSETS等），从Profile注入
│   └── language_profile.py  # NEW: LanguageProfile 抽象基类
├── primitives/
│   ├── encoder.py           # 通用编码框架，从Profile读取段配置
│   ├── id_encoder.py        # 通用ID框架，从Profile读取段配置
│   ├── normalizer/
│   │   ├── normalizer.py    # 通用归一化框架
│   │   └── normalizers/     # NEW: 各语言归一化器
│   │       ├── zh.py        # 中文归一化（现有逻辑）
│   │       └── en.py        # 英文归一化
│   └── tokenizer/
│       ├── tokenizer.py     # 通用Tokenizer接口
│       └── tokenizers/      # NEW: 各语言切分器
│           ├── zh.py        # 中文字级切分（现有逻辑）
│           └── en.py        # 英文单词级切分
├── languages/               # NEW: 语言Profile定义
│   ├── zh.py                # ChineseProfile
│   └── en.py                # EnglishProfile
```

### 2.2 LanguageProfile 接口定义

```python
@dataclass(frozen=True)
class SegmentConfig:
    """单个段的配置。"""
    name: str                    # "G" | "P" | "R" | "S" | "L" | "C"
    dim: int                     # 该段维度数
    sub_dims: list[int]          # 子层维度分配（如S段[16,8,6,2]）
    block_weight: float          # 块权重
    category_counts: dict        # 各子层类别数（如{"structure_type": 11, "stroke_bucket": 5}）
    enabled: bool                # 是否启用
    source: str                  # 数据源描述


@dataclass(frozen=True)
class LanguageProfile:
    """语言适配Profile。"""
    lang_code: str               # "zh" | "en" | "ja" | "ko"
    seg_offsets: dict[str, list[int]]  # {"G": [0,8], "P": [8,16], ...}
    coord_full_dim: int          # 总维度（192）
    id_total_length: int         # ID总长度
    id_seg_lengths: dict[str, int]  # {"G": 2, "P": 2, "R": 3, "S": 6, ...}
    segments: dict[str, SegmentConfig]  # 各段配置
    origin_token: str            # 原点token（中文="零"，英文="zero"）
    tokenizer_cls: type          # Tokenizer实现类
    normalizer_cls: type         # Normalizer实现类
    feature_extractor_cls: type  # FeatureExtractor实现类
    id_encoder_cls: type         # IdEncoder实现类
```

### 2.3 运行时流程

```
输入文本
  → LanguageProfile.tokenizer.tokenize(text)     # 切分为token序列
  → LanguageProfile.normalizer.normalize(tokens) # 归一化
  → LanguageProfile.feature_extractor.extract(token)  # 逐token提取特征
  → LanguageProfile.id_encoder.encode(features)       # 逐token生成ID
  → 通用编码器：特征→球面码→坐标（复用现有sphere_code）
  → 召回（Trie + 倒排 + Bloom，复用现有引擎）
  → 精排（子序列DTW，复用现有reranker）
```

---

## 三、英文坐标空间设计（192维）

### 3.1 维度分配

总维度保持 **192 维**，各段维度与中文一致，确保 DTW 精排和索引结构无需修改：

| 段 | 维度 | 英文含义 | 中文含义（对照） |
|----|------|----------|------------------|
| G  | 8    | 拼写特征（字母N-gram） | 字形特征（结构+笔画） |
| P  | 8    | 发音特征（音素映射） | 拼音特征（声母+韵母） |
| R  | 16   | 词根特征（词干+词缀） | 部首特征（语义+编号） |
| S  | 32   | 语义特征（WordNet） | 语义树（L1-L4） |
| L  | 64   | 预留（路径2：共现矩阵） | 预留 |
| C  | 64   | 预留（路径2：混淆段） | 预留 |

**SEG_OFFSETS**（与中文完全一致）：
```python
{"G": [0, 8], "P": [8, 16], "R": [16, 32], "S": [32, 64], "L": [64, 128], "C": [128, 192]}
```

### 3.2 G段：拼写特征（8维）

**目标**：使拼写相似的单词在G段坐标上距离极近，实现拼写容错和词形变化捕获。

**方法**：字母 N-gram 哈希映射到球面码。

**子层分配**：
- G1（4维）：2-gram 哈希 → 球面码
- G2（4维）：3-gram 哈希 → 球面码

**编码流程**：
1. 对单词提取所有 2-gram（如 `apple` → `ap, pp, pl, le`）和 3-gram（`app, ppl, ple`）
2. 每个 N-gram 通过确定性哈希（SHA256前16位）映射到一个类别ID
3. 2-gram 类别数：`G_2GRAM_COUNT = 1024`（哈希模1024）
4. 3-gram 类别数：`G_3GRAM_COUNT = 1024`（哈希模1024）
5. 每个子层通过球面码（Halton+Box-Muller）映射到4维坐标
6. 单词的G段坐标 = 其所有N-gram对应球面码的**均值**

**关键性质**：
- `apple` 和 `apples`：2-gram集合几乎相同（仅差`es`），G段坐标极近
- `recieve` 和 `receive`：2-gram集合仅差1个gram（`ie` vs `ei`），G段坐标接近
- `run` 和 `running`：共享`ru`/`un`/`run`等gram，G段坐标较近

**数据源**：无需外部数据，纯算法计算（哈希+球面码表预生成）。

### 3.3 P段：发音特征（8维）

**目标**：使同音词（如 `right`/`write`/`rite`）在P段坐标上重合或极近。

**方法**：CMUdict 音素字典映射。

**子层分配**：
- P1（4维）：辅音分类 → 球面码
- P2（4维）：元音分类 → 球面码

**辅音分类**（按发音部位，6类，与中文声母分类对齐）：

| 类别 | 发音部位 | 示例音素 |
|------|----------|----------|
| 0    | 双唇/唇齿 | B, P, M, F, V |
| 1    | 齿/齿龈   | T, D, S, Z, N, L, TH, DH |
| 2    | 软腭/声门 | K, G, NG, HH |
| 3    | 腭/龈腭   | CH, JH, SH, ZH, R, Y |
| 4    | 无辅音   | （元音开头） |
| 5    | 其他/复合 | W, 复合辅音 |

**元音分类**（按元音特征，6类，与中文韵母分类对齐）：

| 类别 | 元音特征 | 示例音素 |
|------|----------|----------|
| 0    | 短元音   | IH, EH, AH, UH |
| 1    | 长元音   | IY, UW, AA, ER |
| 2    | 双元音   | EY, AY, OW, AW, OY |
| 3    | 轻元音   | AH(弱), ER(弱) |
| 4    | 鼻元音   | （英语无，预留） |
| 5    | 空       | （无元音，预留） |

**编码流程**：
1. 查 CMUdict 获取单词的 ARPAbet 音素序列（如 `RIGHT` → `R AY T`）
2. 取首个辅音 → 辅音分类（0-5）→ P1球面码
3. 取主要元音 → 元音分类（0-5）→ P2球面码
4. 拼接8维 → L2归一化 → 乘权重 `p(0.05)`

**OOV处理**：CMUdict未收录的单词，使用字母-音素规则（letter-to-sound rules）估算首辅音和主元音分类，或降级为全零（但G段仍有坐标）。

**数据源**：CMUdict（开源，~134k词条），确定性映射。

### 3.4 R段：词根特征（16维）

**目标**：使同源词（如 `run`/`running`/`ran`）在R段坐标上重合或极近。

**方法**：Porter Stemmer / Snowball 词干提取 + 词缀分类。

**子层分配**：
- R1（8维）：词干语义分类 → 球面码
- R2（8维）：词缀类型 → 球面码

**词干语义分类**（6类，与中文部首语义分类对齐）：

| 类别 | 语义类别 | 示例词干 |
|------|----------|----------|
| 0    | 动作/运动 | run, walk, jump, fly |
| 1    | 物体/实体 | car, book, tree, house |
| 2    | 属性/状态 | big, red, fast, good |
| 3    | 关系/抽象 | in, on, with, love |
| 4    | 人/生物   | man, dog, fish, child |
| 5    | 其他      | the, of, and, by |

**词缀类型分类**（8类）：

| 类别 | 词缀类型 | 示例 |
|------|----------|------|
| 0    | 无词缀（原形） | run, car |
| 1    | -s（复数/三单） | runs, cars |
| 2    | -ed（过去式） | ran→run, walked |
| 3    | -ing（进行式） | running, walking |
| 4    | -er/-or（施事者） | runner, teacher |
| 5    | -ly（副词） | quickly, badly |
| 6    | -tion/-ment（名词化） | action, movement |
| 7    | 其他/不规则 | better→good, went→go |

**编码流程**：
1. Porter Stemmer 提取词干（如 `running` → `run`）
2. 词干通过确定性哈希映射到语义分类（0-5）→ R1球面码
3. 原词与词干的差异 → 词缀类型分类（0-7）→ R2球面码
4. 拼接16维 → L2归一化 → 乘权重 `r(0.10)`

**关键性质**：
- `run`/`running`/`ran`：词干都是`run`，R1坐标完全相同；R2坐标因词缀不同而略有差异
- `runner`：词干`run`，R1相同；词缀`-er`，R2与`running`不同但接近

**数据源**：Porter Stemmer（纯算法，无外部数据）；语义分类用确定性哈希（词干SHA256前16位模6）。

### 3.5 S段：语义特征（32维）

**目标**：使近义词（如 `car`/`automobile`）在S段坐标上对齐。

**方法**：WordNet Synset 映射，复用中文S段的四层结构。

**子层分配**（与中文完全一致）：

| 子层 | 维度 | 编码方式 | 英文含义 |
|------|------|----------|----------|
| L1   | 16维 one-hot | 直接one-hot，溢出hash | WordNet顶层大类（25个noun类别） |
| L2   | 8维球面码 | Halton+Box-Muller | WordNet二级类别 |
| L3   | 6维球面码 | Halton+Box-Muller | WordNet三级类别（Synset） |
| L4   | 2维圆周 | 解析解 θ=2π·i/n | 同Synset内的词义区分 |

**WordNet层级映射**：

WordNet 的名词分类体系有 25 个顶层类别（`noun.Tops`, `noun.act`, `noun.animal`, `noun.artifact`, `noun.attribute`, `noun.body`, `noun.cognition`, `noun.communication`, `noun.event`, `noun.feeling`, `noun.food`, `noun.group`, `noun.location`, `noun.motive`, `noun.object`, `noun.person`, `noun.phenomenon`, `noun.plant`, `noun.possession`, `noun.process`, `noun.quantity`, `noun.relation`, `noun.shape`, `noun.state`, `noun.substance`）。

- **L1**：25个顶层类别 → 16维one-hot（溢出时hash%16）
- **L2**：每个L1下的二级分类 → 8维球面码（类别数动态）
- **L3**：具体Synset → 6维球面码（~82k noun synsets）
- **L4**：同一Synset内的不同词义 → 2维圆周

**编码流程**：
1. 查 WordNet 获取单词的首选 Synset（取最常用词义）
2. 从 Synset 向上遍历到顶层类别 → L1分类
3. 取二级父节点 → L2分类
4. Synset本身 → L3分类
5. 同Synset内的词义序号 → L4
6. 拼接32维 → L2归一化 → 乘权重 `s(0.25)`

**关键性质**：
- `car` 和 `automobile`：同一Synset（`noun.artifact` → `motor_vehicle` → `car`），S段坐标完全相同
- `car` 和 `truck`：不同Synset但同L1/L2，S段坐标接近
- `bank`（河岸）和 `bank`（银行）：不同Synset，L1可能不同，S段坐标有区分

**OOV处理**：WordNet未收录的单词，降级为：L1=hash(word)%25，L2-L4=0。但G段仍有坐标，不会成为盲区。

**数据源**：WordNet（NLTK内置，~155k词条，~117k synsets），确定性映射。

### 3.6 块权重

与中文保持一致：

| 段 | 权重 | 说明 |
|----|------|------|
| G  | 0.05 | 拼写特征，权重低（容错辅助） |
| P  | 0.05 | 发音特征，权重低（同音辅助） |
| R  | 0.10 | 词根特征，权重中（形态归一） |
| S  | 0.25 | 语义特征，权重高（核心匹配） |
| L  | 0.0  | 预留 |
| C  | 0.0  | 预留 |

**active_dims = 64**（G+P+R+S前64维），与中文一致。

### 3.7 原点Token

英文原点token：`"zero"`

- `zero` 的各段坐标作为原点，所有其他单词的坐标通过相对偏移定位
- 选择 `zero` 的理由：与中文原点 `零` 语义对应，且 `zero` 在G/P/R/S各段都有明确非零特征

---

## 四、英文ID编码方案

### 4.1 ID格式

总长保持 **21字符**，各段长度与中文一致：

| 段 | 长度 | 英文含义 | 编码规则 |
|----|------|----------|----------|
| G  | 2    | 拼写特征码 | G[0]=2-gram主类码, G[1]=3-gram主类码 |
| P  | 2    | 发音特征码 | P[0]=辅音×元音组合码(Base36), P[1]=重音码 |
| R  | 3    | 词根特征码 | R[0]=词干语义码, R[1:3]=词缀类型码 |
| S  | 6    | 语义特征码 | S[0]=L1, S[1:3]=L2, S[3:6]=L3 (Base36) |
| L  | 4    | 预留 | "0000" |
| C  | 4    | 预留 | "0000" |

### 4.2 各段编码规则

**G段**（2字符）：
- G[0]：单词所有2-gram的哈希均值模36 → Base36 1字符
- G[1]：单词所有3-gram的哈希均值模36 → Base36 1字符

**P段**（2字符）：
- P[0]：辅音分类(0-5) × 元音分类(0-5) → 6×6=36组合 → Base36 1字符（与中文IF_COMBINE完全对齐）
- P[1]：重音码（0=无重音, 1=首音节重, 2=次音节重, 3=末音节重, 4=双音节重, 5=其他）

**R段**（3字符）：
- R[0]：词干语义分类(0-5) → 1字符
- R[1:3]：词缀类型(0-7) → 零填充2字符

**S段**（6字符）：
- S[0]：L1类别(0-24) → Base36 1字符（容量36 ≥ 25）
- S[1:3]：L2类别 → Base36 2字符
- S[3:6]：L3 Synset ID → Base36 3字符

### 4.3 示例

| 单词 | G | P | R | S | L | C | 完整ID |
|------|---|---|---|---|---|---|--------|
| run  | K7 | 10 | 0A0 | 7B3F2A | 0000 | 0000 | K710A07B3F2A00000000 |
| running | K7 | 10 | 031 | 7B3F2A | 0000 | 0000 | K7100317B3F2A00000000 |
| automobile | A3 | 01 | 1A0 | 7B3F2A | 0000 | 0000 | A3011A07B3F2A00000000 |

注意：`run` 和 `running` 的 G/P/S 段相同，仅 R 段因词缀不同而差异（`0A0` vs `031`），确保同源词在召回和精排中高度对齐。

---

## 五、英文归一化层

### 5.1 归一化规则

| 规则 | 处理 | 中文对照 |
|------|------|----------|
| E1 | 小写化（`The` → `the`） | 无对应（中文无大小写） |
| E2 | 常见拼写纠错（`recieve` → `receive`） | R1繁简转换 |
| E3 | 缩写展开（`don't` → `do not`, `can't` → `cannot`） | R3异体字映射 |
| E4 | 标点跳过 | R4标点跳过（相同） |
| E5 | NFC规范化 | R5 NFC（相同） |
| E6 | 零宽/BOM/控制符清除 | R6（相同） |
| E7 | 空白折叠 | R7（相同） |

### 5.2 拼写纠错词典

- 使用确定性硬映射词典（~500条常见拼写错误），不依赖在线API
- 词典格式：`misspelling,correct_form`
- 未覆盖的拼写错误依靠G段N-gram坐标软匹配处理

### 5.3 缩写展开词典

- 使用确定性硬映射词典（~200条常见缩写）
- 词典格式：`abbreviation,expanded_form`
- 覆盖：`don't`→`do not`, `can't`→`cannot`, `won't`→`will not`, `it's`→`it is` 等

---

## 六、英文Tokenizer

### 6.1 切分规则

```python
class EnglishTokenizer:
    def tokenize(self, text: str) -> list[str]:
        # 1. 按空格和标点切分
        # 2. 标点作为分隔符，不作为token
        # 3. 缩写词（如 U.S.A.）合并为单个token
        # 4. 数字（如 3.14）合并为单个token
        # 5. 连字符词（如 state-of-the-art）合并为单个token
```

**示例**：
- `The quick brown fox` → `["The", "quick", "brown", "fox"]`
- `state-of-the-art design` → `["state-of-the-art", "design"]`
- `U.S.A. is a country` → `["U.S.A.", "is", "a", "country"]`
- `3.14 is pi` → `["3.14", "is", "pi"]`

### 6.2 与中文字级切分的对齐

| 维度 | 中文 | 英文 |
|------|------|------|
| 切分单元 | 汉字 | 单词 |
| 序列长度 | 1字=1点 | 1词=1点 |
| DTW匹配 | 字序列对齐 | 词序列对齐 |
| 召回索引 | 每字ID的S段 | 每词ID的S段 |
| 精排距离 | 字坐标序列DTW | 词坐标序列DTW |

**关键对齐**：英文的"单词"与中文的"汉字"在系统中是完全对等的坐标单元。一个英文查询 `The quick brown fox` 产生4个坐标点，与中文查询 `快速的棕色狐狸` 产生6个坐标点，在DTW精排中的处理方式完全一致。

---

## 七、OOV与错别字处理

### 7.1 三层防御

| 层 | 机制 | 覆盖率 | 效果 |
|----|------|--------|------|
| 预处理层 | 拼写纠错词典 + 缩写展开 | ~500常见错误 | 硬映射，完全纠错 |
| G段软匹配 | 字母N-gram哈希坐标 | 100%（所有词都有N-gram） | 拼写相似→坐标接近 |
| S段降级 | WordNet未收录→hash(word)%25 | 100%（所有词都有L1分类） | 语义降级但不盲区 |

### 7.2 OOV示例

**场景**：用户查询 `OpenAI`（自造词，不在任何词典中）

| 段 | 处理 | 结果 |
|----|------|------|
| G段 | 2-gram: `op,pe,en,nA,AI` + 3-gram: `ope,pen,enA,nAI` → 哈希→球面码 | 非零坐标 |
| P段 | CMUdict未收录 → letter-to-sound规则估算：首辅音=无(4), 主元音=短元音(0) | 降级坐标 |
| R段 | Porter Stemmer: `OpenAI` → `openai`（无词缀）→ 语义hash%6 | 非零坐标 |
| S段 | WordNet未收录 → L1=hash("openai")%25, L2-L4=0 | 降级坐标 |

**结果**：`OpenAI` 获得非零坐标，可通过G段拼写相似性被检索到（如与 `open` 的G段坐标接近）。

### 7.3 拼写错误示例

**场景**：用户查询 `recieve`（正确拼写 `receive`）

| 段 | `recieve` | `receive` | 距离 |
|----|-----------|-----------|------|
| G段 | 2-gram: `re,ec,ci,ie,ev,ve` | 2-gram: `re,ec,ce,ei,iv,ve` | 极近（仅差2个gram） |
| P段 | CMUdict可能未收录→降级 | `R IH S IY V`→辅音1×元音0 | 可能不同 |
| R段 | stem=`reciev`→语义hash%6 | stem=`receiv`→语义hash%6 | 接近（hash可能不同） |
| S段 | WordNet未收录→降级 | `noun.cognition`→L1=7 | 可能不同 |

**结果**：即使预处理层未纠错，G段坐标接近确保DTW精排中 `recieve` 和 `receive` 的距离远小于完全不相关的词。

---

## 八、召回层适配

### 8.1 Trie索引

- 中文：S段6字符前缀匹配（同大类/中类/小类）
- 英文：完全相同的机制——S段6字符前缀匹配
- 英文S段：L1(1字符) + L2(2字符) + L3(3字符)，前缀匹配语义：
  - 前1字符相同 = 同WordNet顶层类别
  - 前3字符相同 = 同二级类别
  - 全6字符相同 = 同Synset

### 8.2 Bloom索引

- 中文：提取G+R+S段（跳过P段，因多音字不稳定）
- 英文：提取G+R+S段（跳过P段，因同音词的P段可能不稳定）
- n-gram签名机制完全复用，只是N-gram的定义从"汉字ID的gram"变为"单词ID的gram"

### 8.3 倒排索引

- 中文：S段倒排 + 位置窗口
- 英文：完全相同的机制——S段倒排 + 位置窗口
- 位置窗口：中文是"字位置"，英文是"词位置"，语义完全对齐

### 8.4 召回融合

四路召回 + 加权融合公式完全复用，无需修改：

```
fused = 1 − ∏(1 − w_route × score_norm_route)
```

权重：Trie=0.2, 倒排=0.3, 2-gram Bloom=0.25, 3-gram Bloom=0.25

---

## 九、精排层适配

### 9.1 DTW精排

**完全复用，零修改**。

- 中文：字坐标序列的子序列DTW
- 英文：词坐标序列的子序列DTW
- `active_dims=64`（G+P+R+S前64维），与中文一致
- 三件套剪枝、片段提取、粗排过滤、动态滑动Band——全部复用

### 9.2 匹配示例

**查询**：`The quick brown fox` → 4个坐标点 `[c_The, c_quick, c_brown, c_fox]`

**知识库**：`A quick brown fox jumps` → 5个坐标点 `[c_A, c_quick, c_brown, c_fox, c_jumps]`

**子序列DTW**：
- 查询4点必须在DTW路径中被完全消费
- 知识库5点可以跳过 `c_A`（免费跳过）
- 最优对齐：`[_, c_quick, c_brown, c_fox, _]` 匹配 `[c_The→跳过, c_quick, c_brown, c_fox, c_jumps→跳过]`
- DTW距离 = `D(4, 5)` 的最小值

### 9.3 顺序对抗

与中文一样，英文词序敏感：
- `dog bites man` vs `man bites dog`：DTW距离较大（词坐标序列顺序不同）
- BM25（词袋模型）无法区分这两个句子的顺序差异

---

## 十、数据文件结构

### 10.1 英文数据文件

| 文件 | 格式 | 说明 |
|------|------|------|
| `en_word_coordinate.csv` | `word, coord_s(32维), coord_full(192维), coord_id(21字符), is_oov` | 单词坐标表 |
| `en_word_features.csv` | `word, g_2gram_hash, g_3gram_hash, consonant_class, vowel_class, stress_code, stem, stem_semantic_class, affix_type, synset_id, l1_id, l2_id, l3_id, l4_id, is_polysemy, is_oov` | 单词特征表 |
| `en_word_id_map.csv` | `word, coord_id(21字符), is_oov` | 单词ID映射表 |

### 10.2 词典数据

| 文件 | 来源 | 说明 |
|------|------|------|
| `en_cmu_dict.json` | CMUdict | 音素字典（~134k词条） |
| `en_wordnet_map.json` | WordNet | Synset映射（~155k词条） |
| `en_spelling_fixes.csv` | 人工整理 | 常见拼写纠错词典（~500条） |
| `en_abbreviations.csv` | 人工整理 | 缩写展开词典（~200条） |

### 10.3 数据目录结构

```
coordmatch-data/
├── src/coordmatch_data/
│   ├── data/
│   │   ├── zh/                    # NEW: 中文数据子目录
│   │   │   ├── char_coordinate.csv
│   │   │   ├── char_features.csv
│   │   │   ├── char_id_map.csv
│   │   │   └── char_semantic_map.csv
│   │   ├── en/                    # NEW: 英文数据子目录
│   │   │   ├── en_word_coordinate.csv
│   │   │   ├── en_word_features.csv
│   │   │   ├── en_word_id_map.csv
│   │   │   ├── en_cmu_dict.json
│   │   │   ├── en_wordnet_map.json
│   │   │   ├── en_spelling_fixes.csv
│   │   │   └── en_abbreviations.csv
│   │   └── semantic_tree.json     # 保留在根目录（中文语义树）
```

---

## 十一、接口扩展

### 11.1 新增接口

| 接口 | 位置 | 说明 |
|------|------|------|
| `LanguageProfile` | `core/language_profile.py` | 语言Profile抽象，包含所有语言配置 |
| `TokenizerInterface` | `primitives/interfaces.py` | 切分器接口（从内部模块升级为正式接口） |
| `FeatureExtractorInterface` | `primitives/interfaces.py` | 特征提取器接口（从不进接口改为进接口） |

### 11.2 修改的接口

| 接口 | 修改 | 说明 |
|------|------|------|
| `NormalizerInterface` | 已有 | 英文Normalizer实现该接口 |
| `DistanceFunctionInterface` | 不变 | 语言无关 |
| `SphereCodeGeneratorInterface` | 不变 | 语言无关 |
| L2 Storage 接口（5个） | 不变 | 语言无关 |

### 11.3 FeatureExtractor 从"不进接口"改为"进接口"

**原设计**（M5）：`FeatureEncoder` 不进接口，因为"换特征 = 换坐标空间 = 数据不兼容"。

**多语言调整**：引入 `LanguageProfile` 后，`FeatureExtractor` 变为语言可切换的组件。不同语言的 FeatureExtractor 实现同一个接口，但产出兼容的坐标空间（192维，相同的SEG_OFFSETS）。

**关键约束**：不同语言的坐标空间**不跨语言兼容**（中文条目和英文条目不能在同一个知识库中混合检索），但**同一语言内**的坐标空间完全兼容。

---

## 十二、实施路径

### 12.1 Phase 1：框架搭建（2周）

1. 创建 `LanguageProfile` 抽象基类和 `SegmentConfig` 数据类
2. 将中文现有配置提取为 `ChineseProfile`
3. 重构 `contract.py` 中的硬编码常量，改为从 Profile 注入
4. 重构 `encoder.py`、`id_encoder.py`、`normalizer.py`、`tokenizer.py` 接受 Profile 参数
5. 全量回归测试确保中文功能不受影响

### 12.2 Phase 2：英文数据生成（2周）

1. 编写 `scripts/en_generate_coordinates.py`：英文单词坐标生成脚本
2. 编写 `scripts/en_generate_ids.py`：英文单词ID生成脚本
3. 准备 CMUdict、WordNet 数据映射
4. 准备拼写纠错词典和缩写展开词典
5. 生成 `en_word_coordinate.csv`、`en_word_features.csv`、`en_word_id_map.csv`

### 12.3 Phase 3：英文Profile实现（2周）

1. 实现 `EnglishTokenizer`（单词级切分）
2. 实现 `EnglishNormalizer`（小写化、拼写纠错、缩写展开）
3. 实现 `EnglishFeatureExtractor`（G/P/R/S四段特征提取）
4. 实现 `EnglishIdEncoder`（英文ID编码）
5. 实现 `EnglishProfile`（组装所有英文配置）

### 12.4 Phase 4：测试与验证（1周）

1. 英文单元测试：Tokenizer、Normalizer、FeatureExtractor、IdEncoder
2. 英文集成测试：索引→召回→精排→匹配全流程
3. 英文基准测试：5场景横向对比（coordmatch vs BM25）
4. 混合语言隔离测试：确保中英文知识库不串扰

### 12.5 Phase 5：扩展语言（后续）

日语、韩语等语言的适配，遵循相同的 LanguageProfile 框架，只需：
1. 定义该语言的 SegmentConfig（G/P/R/S各段特征）
2. 实现该语言的 Tokenizer、Normalizer、FeatureExtractor、IdEncoder
3. 生成该语言的数据文件
4. 不需要修改任何算法层代码

---

## 十三、关键设计决策

### 13.1 为什么选择单词级而非字母级？

| 维度 | 字母级 | 单词级（选择） |
|------|--------|----------------|
| 与中文对齐 | 每字母=1点，序列长 | 每词=1点，序列长度与中文句长可比 |
| 语义粒度 | 字母无语义，S段无法定义 | 单词有明确语义，S段可映射WordNet |
| DTW效率 | 序列过长（100字母=100点），DTW慢 | 序列适中（10词=10点），DTW高效 |
| 拼写容错 | 需要额外的N-gram层 | G段N-gram直接内置 |
| 词形变化 | 无法处理（`run`和`running`字母序列差异大） | R段词干提取直接处理 |

### 13.2 为什么保持192维不变？

- **DTW精排无需修改**：坐标维度一致，所有距离计算、剪枝、滑动Band逻辑完全复用
- **索引结构无需修改**：Trie、Bloom、倒排索引的键都是S段ID，维度不影响索引结构
- **召回融合无需修改**：融合公式只涉及分数，与维度无关
- **active_dims=64**：与中文一致，确保精排效率不变

### 13.3 为什么G段用N-gram均值而非向量拼接？

- **维度约束**：G段只有8维，无法容纳完整的N-gram向量（FastText通常用300维）
- **均值方案**：单词的所有N-gram球面码取均值，得到一个"代表点"，拼写相似的单词均值接近
- **确定性**：哈希+球面码表预生成，完全确定性可复现

### 13.4 为什么P段跳过Bloom索引？

- 与中文相同的设计理由：多音字/同音词的P段不稳定
- 英文中同音词（`right`/`write`）的P段坐标相同，但G/R/S段不同，Bloom索引用G+R+S段已足够区分

---

## 十四、风险与缓解

| 风险 | 影响 | 缓解 |
|------|------|------|
| CMUdict覆盖率不足 | ~20%英文单词无音素映射 | P段降级为letter-to-sound规则估算，不影响G/R/S段 |
| WordNet覆盖率不足 | ~15%英文单词无Synset | S段降级为hash(word)%25，L1有值，L2-L4=0 |
| Porter Stemmer不准确 | 不规则变化（`went`→`went`而非`go`） | 预处理层补充不规则变化词典 |
| N-gram哈希碰撞 | 不同N-gram映射到同一类别 | 球面码本身有区分度，碰撞概率低（1024类） |
| 英文DTW序列过短 | 1-3词查询的DTW矩阵太小 | 子序列DTW对短序列天然支持，无问题 |
| 中英文混合查询 | 用户在同一查询中混合中英文 | 路径2预留：L段可用于跨语言桥接 |

---

## 附录A：中文与英文对照表

| 维度 | 中文 | 英文 |
|------|------|------|
| 切分单元 | 汉字 | 单词 |
| 原点token | 零 | zero |
| G段(8维) | 结构类型(11)+笔画桶(5) | 2-gram哈希(1024)+3-gram哈希(1024) |
| P段(8维) | 声母(22)+韵母(37) | 辅音分类(6)+元音分类(6) |
| R段(16维) | 部首语义(6)+部首编号(202) | 词干语义(6)+词缀类型(8) |
| S段(32维) | 词林L1-L4 | WordNet L1-L4 |
| 归一化 | 繁简+异体+全半角 | 小写+拼写纠错+缩写展开 |
| ID总长 | 21字符 | 21字符 |
| SEG_OFFSETS | 完全一致 | 完全一致 |
| 块权重 | 完全一致 | 完全一致 |
| active_dims | 64 | 64 |
| 算法层 | — | 完全复用 |

## 附录B：英文G段N-gram哈希详细设计

```python
def compute_g_segment(word: str) -> np.ndarray:
    """计算单词的G段8维坐标。"""
    word_lower = word.lower()
    
    # 2-gram
    bigrams = [word_lower[i:i+2] for i in range(len(word_lower) - 1)]
    if not bigrams:
        bigrams = [word_lower]
    
    # 3-gram
    trigrams = [word_lower[i:i+3] for i in range(len(word_lower) - 2)]
    if not trigrams:
        trigrams = [word_lower]
    
    # 哈希映射到类别
    bigram_classes = [int(hashlib.sha256(bg.encode()).hexdigest()[:8], 16) % 1024 for bg in bigrams]
    trigram_classes = [int(hashlib.sha256(tg.encode()).hexdigest()[:8], 16) % 1024 for tg in trigrams]
    
    # 球面码查表 + 均值
    g1_coords = np.mean([SPHERE_CODE_TABLE_4D_1024[c] for c in bigram_classes], axis=0)
    g2_coords = np.mean([SPHERE_CODE_TABLE_4D_1024[c] for c in trigram_classes], axis=0)
    
    g_segment = np.concatenate([g1_coords, g2_coords])  # 8维
    return g_segment
```

## 附录C：英文P段CMUdict映射详细设计

```python
# ARPAbet → 辅音分类映射
CONSONANT_CLASS = {
    'B': 0, 'P': 0, 'M': 0, 'F': 0, 'V': 0,           # 双唇/唇齿
    'T': 1, 'D': 1, 'S': 1, 'Z': 1, 'N': 1, 'L': 1,   # 齿/齿龈
    'TH': 1, 'DH': 1,
    'K': 2, 'G': 2, 'NG': 2, 'HH': 2,                  # 软腭/声门
    'CH': 3, 'JH': 3, 'SH': 3, 'ZH': 3, 'R': 3, 'Y': 3, # 腭/龈腭
    'W': 5,                                              # 其他
}

# ARPAbet → 元音分类映射
VOWEL_CLASS = {
    'IH': 0, 'EH': 0, 'AH': 0, 'UH': 0,                # 短元音
    'IY': 1, 'UW': 1, 'AA': 1, 'ER': 1,                # 长元音
    'EY': 2, 'AY': 2, 'OW': 2, 'AW': 2, 'OY': 2,       # 双元音
    'AX': 3,                                            # 轻元音
}

def compute_p_segment(word: str, cmu_dict: dict) -> np.ndarray:
    """计算单词的P段8维坐标。"""
    phonemes = cmu_dict.get(word.upper(), [])
    
    if not phonemes:
        # OOV: letter-to-sound规则估算
        return estimate_p_segment_oov(word)
    
    # 找首个辅音
    consonant_class = 4  # 默认：无辅音
    for p in phonemes:
        if p in CONSONANT_CLASS:
            consonant_class = CONSONANT_CLASS[p]
            break
    
    # 找主要元音
    vowel_class = 5  # 默认：空
    for p in phonemes:
        if p in VOWEL_CLASS:
            vowel_class = VOWEL_CLASS[p]
            break
    
    # 球面码查表
    p1_coords = SPHERE_CODE_TABLE_4D_6[consonant_class]
    p2_coords = SPHERE_CODE_TABLE_4D_6[vowel_class]
    
    p_segment = np.concatenate([p1_coords, p2_coords])  # 8维
    return p_segment
```