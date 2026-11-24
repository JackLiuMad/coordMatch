"""示例 3：自定义存储后端。

演示如何通过接口抽象替换存储后端：
  默认 SQLite → 自定义内存存储

用法: PYTHONPATH="src;coordmatch-data/src" python examples/custom_storage.py
"""

from coordmatch.storage.interfaces import EntryStoreInterface, InvertedIndexInterface


class InMemoryEntryStore(EntryStoreInterface):
    """内存条目存储（演示自定义实现）。"""

    def __init__(self):
        self._data: dict[str, dict] = {}

    def insert_kb_entry(self, entry_id, kb_id, content_text, content_raw,
                        content_hash, norm_offset_map, coord_seq_ref,
                        id_sequence, space_version, text_norm_version,
                        permissions=None, quality_flag="normal"):
        self._data[entry_id] = {
            "entry_id": entry_id, "kb_id": kb_id,
            "content_text": content_text, "content_raw": content_raw,
            "content_hash": content_hash,
            "norm_offset_map": norm_offset_map,
            "coord_seq_ref": coord_seq_ref,
            "id_sequence": id_sequence,
            "space_version": space_version,
            "text_norm_version": text_norm_version,
            "permissions": permissions,
            "quality_flag": quality_flag,
        }

    def get_kb_entry(self, entry_id):
        return self._data.get(entry_id)


class InMemoryInvertedIndex(InvertedIndexInterface):
    """内存倒排索引（演示自定义实现）。"""

    def __init__(self):
        self._data: list[tuple] = []

    def insert_seg_inverted(self, seg_name, seg_code, entry_id, position):
        self._data.append((seg_name, seg_code, entry_id, position))


def main():
    print("自定义存储后端示例")
    print()

    entry_store = InMemoryEntryStore()
    inv_index = InMemoryInvertedIndex()

    entry_store.insert_kb_entry(
        entry_id="e1", kb_id="kb1",
        content_text="测试", content_raw="测试",
        content_hash="x" * 64, norm_offset_map=[],
        coord_seq_ref="doc:1", id_sequence=["0" * 21],
        space_version="v1.0", text_norm_version="tn-v1.0",
    )

    inv_index.insert_seg_inverted("S", "AAAAAA", "e1", 0)

    result = entry_store.get_kb_entry("e1")
    print(f"EntryStore: {result['entry_id']} → {result['content_text']}")
    print(f"InvertedIndex: {len(inv_index._data)} 条记录")
    print()

    print("自定义存储后端通过接口抽象实现，无需修改核心代码。")
    print("可替换的后端：SQLite（默认）/ PostgreSQL（生产）/ 自定义")

if __name__ == "__main__":
    main()