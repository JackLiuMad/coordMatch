"""示例 2：繁简变体搜索（coordmatch 核心价值）。

演示 form_variant +28 点的核心能力：
  繁体查询 "曱方提供產品保脗期" → 匹配简体 "甲方提供产品保修期"
  BM25 做不了这种繁简混合匹配。

用法: PYTHONPATH="src;coordmatch-data/src" python examples/form_variant_search.py
"""

from coordmatch.sdk.python import CoordMatchClient

ENTRIES = [
    "甲方提供的产品保修期为一年",
    "乙方承担违约责任并赔偿损失",
    "合同双方应保守商业秘密信息",
    "产品质量标准应符合国家规定",
    "甲方未按期付款应支付滞纳金",
]

QUERIES = [
    ("曱方提供產品保脗期", "繁体变体（核心场景）"),
    ("乙方承擔違約責任", "繁体变体"),
    ("合同雙方保守商業秘密", "繁简混合"),
    ("产品质量标准", "简体精确"),
]

def main():
    with CoordMatchClient() as client:
        print("索引条目...")
        n = client.index("kb1", ENTRIES)
        print(f"  索引 {n} 条\n")

        for query, desc in QUERIES:
            print(f"查询: {query}  ({desc})")
            result = client.match(query, top_k=3, scenario="text")
            for r in result.results:
                print(f"  {r.content_text} (dist={r.distance_primary:.3f})")
            print()

        print("coordmatch 的核心价值：繁简变体匹配（form_variant +28 点 vs BM25）")

if __name__ == "__main__":
    main()