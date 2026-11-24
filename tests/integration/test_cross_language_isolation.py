"""混合语言隔离测试：确保中/英/日/韩知识库不串扰。

验证架构师铁律 T3：数据包分包隔离。
不同语言的数据包完全隔离，防止哈希冲突和跨语言数据污染。

测试策略：
  1. 同一数据库隔离测试：4种语言索引到同一 db，验证查询不跨语言返回
  2. 不同数据库隔离测试：4种语言各自独立 db，验证数据文件不互相影响
"""

from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "coordmatch-data/src"))

from coordmatch.sdk.python import CoordMatchClient
from coordmatch.sdk.en_python import EnglishCoordMatchClient
from coordmatch.sdk.ja_python import JapaneseCoordMatchClient
from coordmatch.sdk.ko_python import KoreanCoordMatchClient


class TestCrossLanguageIsolation:
    """验证不同语言的知识库不会跨语言串扰。"""

    def test_same_db_isolation(self, tmp_path):
        """同一数据库中4种语言索引不串扰。

        所有语言索引到同一个 SQLite 数据库，
        每种语言的查询只应返回该语言的结果。
        """
        db_path = tmp_path / "test_multi.db"

        with CoordMatchClient(db_path) as zh:
            zh.index("zh_kb", ["品质保证", "合同违约责任"])

        with EnglishCoordMatchClient(db_path) as en:
            en.index("en_kb", ["quality assurance", "contract violation"])

        with JapaneseCoordMatchClient(db_path) as ja:
            ja.index("ja_kb", ["製品の品質保証", "契約の違約責任"])

        with KoreanCoordMatchClient(db_path) as ko:
            ko.index("ko_kb", ["품질보증", "계약위반"])

        with CoordMatchClient(db_path) as zh:
            result = zh.match("品质", top_k=10)
            assert len(result.results) > 0
            for r in result.results:
                assert r.entry_id.startswith("zh_kb"), (
                    f"中文查询返回了非中文结果: {r.entry_id}"
                )

        with EnglishCoordMatchClient(db_path) as en:
            result = en.match("quality", top_k=10)
            assert len(result.results) > 0
            for r in result.results:
                assert r.entry_id.startswith("en_kb"), (
                    f"英文查询返回了非英文结果: {r.entry_id}"
                )

        with JapaneseCoordMatchClient(db_path) as ja:
            result = ja.match("製品", top_k=10)
            assert len(result.results) > 0
            for r in result.results:
                assert r.entry_id.startswith("ja_kb"), (
                    f"日语查询返回了非日语结果: {r.entry_id}"
                )

        with KoreanCoordMatchClient(db_path) as ko:
            result = ko.match("품질", top_k=10)
            assert len(result.results) > 0
            for r in result.results:
                assert r.entry_id.startswith("ko_kb"), (
                    f"韩语查询返回了非韩语结果: {r.entry_id}"
                )

    def test_separate_db_independence(self, tmp_path):
        """不同数据库各自独立，互不影响。"""
        zh_db = tmp_path / "zh.db"
        en_db = tmp_path / "en.db"
        ja_db = tmp_path / "ja.db"
        ko_db = tmp_path / "ko.db"

        with CoordMatchClient(zh_db) as zh:
            n = zh.index("kb1", ["品质保证"])
            assert n == 1
            result = zh.match("品质", top_k=5)
            assert len(result.results) > 0

        with EnglishCoordMatchClient(en_db) as en:
            n = en.index("kb1", ["quality assurance"])
            assert n == 1
            result = en.match("quality", top_k=5)
            assert len(result.results) > 0

        with JapaneseCoordMatchClient(ja_db) as ja:
            n = ja.index("kb1", ["製品の品質保証"])
            assert n == 1
            result = ja.match("製品", top_k=5)
            assert len(result.results) > 0

        with KoreanCoordMatchClient(ko_db) as ko:
            n = ko.index("kb1", ["품질보증"])
            assert n == 1
            result = ko.match("품질", top_k=5)
            assert len(result.results) > 0

    def test_chinese_query_no_english_result(self, tmp_path):
        """中文查询不会匹配英文条目（即使在同一数据库中）。"""
        db_path = tmp_path / "test_mix.db"

        with EnglishCoordMatchClient(db_path) as en:
            en.index("en_kb", ["quality", "assurance", "contract"])

        with CoordMatchClient(db_path) as zh:
            result = zh.match("品质", top_k=10)
            for r in result.results:
                assert r.entry_id.startswith("en_kb") is False, (
                    f"中文查询意外匹配了英文条目: {r.entry_id}"
                )

    def test_english_query_no_chinese_result(self, tmp_path):
        """英文查询不会匹配中文条目（即使在同一数据库中）。"""
        db_path = tmp_path / "test_mix2.db"

        with CoordMatchClient(db_path) as zh:
            zh.index("zh_kb", ["品质保证", "合同违约"])

        with EnglishCoordMatchClient(db_path) as en:
            result = en.match("quality", top_k=10)
            for r in result.results:
                assert r.entry_id.startswith("zh_kb") is False, (
                    f"英文查询意外匹配了中文条目: {r.entry_id}"
                )

    def test_korean_query_no_japanese_result(self, tmp_path):
        """韩语查询不会匹配日文条目（即使在同一数据库中）。"""
        db_path = tmp_path / "test_mix3.db"

        with JapaneseCoordMatchClient(db_path) as ja:
            ja.index("ja_kb", ["製品の品質保証"])

        with KoreanCoordMatchClient(db_path) as ko:
            result = ko.match("품질", top_k=10)
            for r in result.results:
                assert r.entry_id.startswith("ja_kb") is False, (
                    f"韩语查询意外匹配了日文条目: {r.entry_id}"
                )