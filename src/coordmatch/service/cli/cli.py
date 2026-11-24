"""L1.pipeline.cli: 流水线 CLI 入口（T6）。

用法:
  python -m coordmatch.service.cli.cli index --kb-id test --input ./docs/ --output-db ./index.db
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

from ...storage.schema import init_db
from ...storage.store import Store
from ...storage.startup_check import startup_check
from ...primitives.normalizer.normalizer import Normalizer
from ...engine.parser import parse_documents
from ...engine.segmenter import segment_text
from ...engine.indexer import Indexer
from ...core.config import get_data_dir


def cmd_index(args: argparse.Namespace) -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent.parent.parent
    data_dir = get_data_dir()
    manifest_path = root / "docs" / "version_manifest.json"

    print("[T6] 启动校验...")
    check = startup_check(data_dir, manifest_path)
    if not check.passed:
        print("  校验失败:")
        for e in check.errors:
            print(f"    - {e}")
        sys.exit(1)
    print("  校验通过")

    print("[T6] 加载 char_id_map...")
    char_id_map = Indexer.load_char_id_map(data_dir / "char_id_map.csv")
    print(f"  字数: {len(char_id_map)}")

    print("[T6] 初始化数据库...")
    db_path = Path(args.output_db)
    conn = init_db(db_path)
    store = Store(conn)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    store.insert_version_manifest(
        space_version=manifest["space_version"],
        text_norm_version=manifest["text_norm_version"],
        coord_hash=check.coord_hash,
        feature_hash=check.feature_hash,
        id_hash=check.id_hash,
        source_hash="",
        generated_by="coord-pipeline",
    )

    normalizer = Normalizer(skip_punctuation=True)
    indexer = Indexer(
        store=store,
        char_id_map=char_id_map,
        space_version=manifest["space_version"],
        text_norm_version=manifest["text_norm_version"],
    )

    print(f"[T6] 解析输入: {args.input}")
    docs = parse_documents(Path(args.input))
    print(f"  文档数: {len(docs)}")

    total_entries = 0
    total_uncovered = 0
    total_degraded = 0

    for doc_name, doc_content in docs:
        doc_stem = Path(doc_name).stem
        segments = segment_text(doc_content, args.kb_id, doc_stem)
        for seg in segments:
            norm_result = normalizer.normalize(seg.content)
            result = indexer.index_entry(
                entry_id=seg.entry_id,
                kb_id=args.kb_id,
                norm_text=norm_result.text,
                raw_text=seg.content,
                norm_offset_map=norm_result.offset_map.to_list(),
                coord_seq_ref=f"{doc_name}:{seg.line_num}",
            )
            total_entries += 1
            total_uncovered += result.uncovered_count
            if result.quality_flag == "degraded":
                total_degraded += 1

    store.commit()
    conn.close()

    elapsed = time.time() - t0
    print(f"\n[T6] 完成: {total_entries} 条目, 耗时 {elapsed:.2f}s")
    print(f"  未登录字: {total_uncovered}")
    print(f"  降级条目: {total_degraded}/{total_entries}")
    print(f"  输出: {db_path}")


def cmd_build_sharded(args: argparse.Namespace) -> None:
    from ...sharing import KnowledgeBaseManager

    t0 = time.time()
    data_dir = get_data_dir()
    input_path = Path(args.input)

    if input_path.is_dir():
        files = sorted(input_path.glob("*.txt"))
    else:
        files = [input_path]

    print(f"[build-sharded] 输入文件: {len(files)} 个")
    manager = KnowledgeBaseManager(
        kb_dir=Path(args.kb_dir),
        data_dir=data_dir,
        kb_id=args.kb_id,
        shard_threshold=args.threshold,
    )
    new_ids = manager.add_files(files)

    elapsed = time.time() - t0
    catalog = manager.load_catalog()
    print(f"\n[build-sharded] 完成: {len(new_ids)} 分片, 耗时 {elapsed:.2f}s")
    print(f"  总条目: {catalog.total_entry_count}")
    print(f"  总分片: {catalog.shard_count}")
    print(f"  输出: {args.kb_dir}")


def cmd_add_files(args: argparse.Namespace) -> None:
    from ...sharing import KnowledgeBaseManager

    data_dir = get_data_dir()
    input_path = Path(args.input)

    if input_path.is_dir():
        files = sorted(input_path.glob("*.txt"))
    else:
        files = [input_path]

    manager = KnowledgeBaseManager(
        kb_dir=Path(args.kb_dir), data_dir=data_dir, kb_id=args.kb_id,
    )
    new_ids = manager.add_files(files)
    print(f"[add-files] 新增 {len(new_ids)} 分片")


def cmd_update_file(args: argparse.Namespace) -> None:
    from ...sharing import KnowledgeBaseManager

    data_dir = get_data_dir()
    manager = KnowledgeBaseManager(
        kb_dir=Path(args.kb_dir), data_dir=data_dir, kb_id=args.kb_id,
    )
    rebuilt = manager.update_file(Path(args.file))
    print(f"[update-file] 重建 {len(rebuilt)} 分片")


def cmd_remove_file(args: argparse.Namespace) -> None:
    from ...sharing import KnowledgeBaseManager

    manager = KnowledgeBaseManager(
        kb_dir=Path(args.kb_dir), data_dir=get_data_dir(), kb_id=args.kb_id,
    )
    removed = manager.remove_file(args.name)
    print(f"[remove-file] 删除 {len(removed)} 分片")


def cmd_export(args: argparse.Namespace) -> None:
    from ...sharing import CKBExporter

    result = CKBExporter.export(
        kb_dir=Path(args.kb_dir),
        output_path=Path(args.output),
        name=args.name or "",
        version=args.version or "1.0.0",
        description=args.description or "",
        author=args.author or "",
    )
    print(f"[export] 输出: {result}")


def cmd_import(args: argparse.Namespace) -> None:
    from ...sharing import CKBImporter

    result = CKBImporter.import_(
        ckb_path=Path(args.ckb),
        output_kb_dir=Path(args.output_dir),
    )
    if result.success:
        print(f"[import] 成功: {result.shard_count} 分片, {result.entry_count} 条目")
    else:
        print(f"[import] 失败: {result.warnings}")
        sys.exit(1)


def cmd_match_sharded(args: argparse.Namespace) -> None:
    from ...sharding import MultiShardEngine

    data_dir = get_data_dir()
    engine = MultiShardEngine(data_dir=data_dir, max_workers=args.workers)

    kb_dir = Path(args.kb_dir)
    shards_dir = kb_dir / "shards"
    for db_path in sorted(shards_dir.glob("shard_*.db")):
        shard_id = db_path.stem
        engine.add_shard(db_path, shard_id, args.kb_id)

    print(f"[match-sharded] 加载 {engine.shard_count} 分片, {engine.total_entry_count} 条目")

    response = engine.match(args.query, top_k=args.top_k)
    print(f"\n查询: {args.query}")
    print(f"结果 (top-{args.top_k}):")
    for i, r in enumerate(response.results):
        print(f"  {i+1}. dist={r.distance_primary:.4f}  kb={r.kb_id}  shard={r.shard_id}")
        print(f"     text: {r.content_text[:60]}...")
    engine.close()


def main():
    parser = argparse.ArgumentParser(description="coord-pipeline")
    sub = parser.add_subparsers(dest="command")

    p_index = sub.add_parser("index", help="索引知识库")
    p_index.add_argument("--kb-id", required=True)
    p_index.add_argument("--input", required=True)
    p_index.add_argument("--output-db", required=True)

    p_build = sub.add_parser("build-sharded", help="构建分片知识库")
    p_build.add_argument("--kb-id", required=True)
    p_build.add_argument("--input", required=True)
    p_build.add_argument("--kb-dir", required=True)
    p_build.add_argument("--threshold", type=int, default=50000)

    p_add = sub.add_parser("add-files", help="向分片知识库添加文件")
    p_add.add_argument("--kb-id", required=True)
    p_add.add_argument("--kb-dir", required=True)
    p_add.add_argument("--input", required=True)

    p_update = sub.add_parser("update-file", help="更新分片知识库中的文件")
    p_update.add_argument("--kb-id", required=True)
    p_update.add_argument("--kb-dir", required=True)
    p_update.add_argument("--file", required=True)

    p_remove = sub.add_parser("remove-file", help="从分片知识库删除文件")
    p_remove.add_argument("--kb-id", required=True)
    p_remove.add_argument("--kb-dir", required=True)
    p_remove.add_argument("--name", required=True)

    p_export = sub.add_parser("export", help="导出 .ckb 包")
    p_export.add_argument("--kb-dir", required=True)
    p_export.add_argument("--output", required=True)
    p_export.add_argument("--name", default="")
    p_export.add_argument("--version", default="1.0.0")
    p_export.add_argument("--description", default="")
    p_export.add_argument("--author", default="")

    p_import = sub.add_parser("import", help="导入 .ckb 包")
    p_import.add_argument("--ckb", required=True)
    p_import.add_argument("--output-dir", required=True)

    p_match_s = sub.add_parser("match-sharded", help="分片知识库查询")
    p_match_s.add_argument("--kb-id", required=True)
    p_match_s.add_argument("--kb-dir", required=True)
    p_match_s.add_argument("--query", required=True)
    p_match_s.add_argument("--top-k", type=int, default=10)
    p_match_s.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()
    commands = {
        "index": cmd_index,
        "build-sharded": cmd_build_sharded,
        "add-files": cmd_add_files,
        "update-file": cmd_update_file,
        "remove-file": cmd_remove_file,
        "export": cmd_export,
        "import": cmd_import,
        "match-sharded": cmd_match_sharded,
    }
    handler = commands.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()