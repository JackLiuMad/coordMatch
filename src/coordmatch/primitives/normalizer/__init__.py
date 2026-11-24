"""L1.normalize: 文本规范化模块（T4）。

规范化规则（text_normalization_spec.md §1，tn-v1.0）：
  R1: 繁简转换（降级：opencc 不可用，跳过）
  R2: 全半角转换（数字/字母/标点转半角）
  R3: 异体字映射（降级：无数据源，跳过）
  R4: 标点跳过（可配开关）
  R5: NFC 规范化（unicodedata.normalize）
  R6: 零宽/BOM/控制符清除
  R7: 空白折叠

偏移映射（text_normalization_spec.md §2）：
  三关系：1-1（普通）、N-1（合并）、1-0（跳过）
"""