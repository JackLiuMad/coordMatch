"""L1.pipeline.parser: 文档解析（T6 步骤 2）。

支持纯文本文件（.txt）和 Markdown 文件（.md）。
按行读取，返回原文列表。
"""

from __future__ import annotations
from pathlib import Path


def parse_document(file_path: Path) -> str:
    """解析文档，返回原文文本。"""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def parse_documents(input_path: Path) -> list[tuple[str, str]]:
    """解析输入路径下的所有文档。

    Returns:
        [(file_name, content), ...]
    """
    results = []
    if input_path.is_file():
        results.append((input_path.name, parse_document(input_path)))
    elif input_path.is_dir():
        for p in sorted(input_path.iterdir()):
            if p.suffix in (".txt", ".md", ".text"):
                results.append((p.name, parse_document(p)))
    return results