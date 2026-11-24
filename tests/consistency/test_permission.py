"""T9 权限过滤测试（方案 §6）。

覆盖：四条放行规则、DB 过滤、越权召回率=0。
"""

from __future__ import annotations
import json

import pytest

from coordmatch.storage.schema import init_db
from coordmatch.storage.store import Store
from coordmatch.engine.permission import (
    UserContext, check_permission, filter_by_permission, resolve_allowed_kbs,
    LEVEL_ORDER,
)


@pytest.fixture
def db_with_permissions(tmp_path):
    """创建含权限标注的 DB。"""
    db_path = tmp_path / "perm.db"
    conn = init_db(db_path)
    store = Store(conn)

    entries = [
        ("e_public", "kb1", {"level": "public"}),
        ("e_internal", "kb1", {"level": "internal"}),
        ("e_secret", "kb1", {"level": "secret"}),
        ("e_roles", "kb1", {"level": "public", "roles": ["admin", "editor"]}),
        ("e_depts", "kb1", {"level": "public", "depts": ["dept_a", "dept_b"]}),
        ("e_explicit", "kb1", {"level": "public", "explicit_users": ["alice", "bob"]}),
        ("e_no_perm", "kb1", None),
        ("e_kb2", "kb2", {"level": "public"}),
    ]
    for entry_id, kb_id, perm in entries:
        store.insert_kb_entry(
            entry_id=entry_id, kb_id=kb_id,
            content_text="test", content_raw="test",
            content_hash="x" * 64, norm_offset_map=[],
            coord_seq_ref="doc:1", id_sequence=["0" * 21],
            space_version="v1.0", text_norm_version="tn-v1.0",
            permissions=perm,
        )
    store.commit()
    return conn


# ── check_permission ──────────────────────────────────────────────

class TestCheckPermission:
    def test_no_permissions_allowed(self):
        user = UserContext(user_id="u1", level="public")
        assert check_permission(None, user) is True
        assert check_permission({}, user) is True

    def test_level_public_allowed(self):
        user = UserContext(user_id="u1", level="public")
        assert check_permission({"level": "public"}, user) is True

    def test_level_insufficient(self):
        user = UserContext(user_id="u1", level="public")
        assert check_permission({"level": "internal"}, user) is False

    def test_level_sufficient(self):
        user = UserContext(user_id="u1", level="secret")
        assert check_permission({"level": "internal"}, user) is True

    def test_level_order(self):
        assert LEVEL_ORDER["public"] < LEVEL_ORDER["internal"]
        assert LEVEL_ORDER["internal"] < LEVEL_ORDER["confidential"]
        assert LEVEL_ORDER["confidential"] < LEVEL_ORDER["secret"]

    def test_roles_empty_allowed(self):
        user = UserContext(user_id="u1", level="public", roles=frozenset())
        assert check_permission({"level": "public", "roles": []}, user) is True

    def test_roles_match(self):
        user = UserContext(user_id="u1", level="public", roles=frozenset({"admin"}))
        assert check_permission(
            {"level": "public", "roles": ["admin", "editor"]}, user,
        ) is True

    def test_roles_no_match(self):
        user = UserContext(user_id="u1", level="public", roles=frozenset({"viewer"}))
        assert check_permission(
            {"level": "public", "roles": ["admin", "editor"]}, user,
        ) is False

    def test_depts_empty_allowed(self):
        user = UserContext(user_id="u1", level="public", dept="")
        assert check_permission({"level": "public", "depts": []}, user) is True

    def test_depts_match(self):
        user = UserContext(user_id="u1", level="public", dept="dept_a")
        assert check_permission(
            {"level": "public", "depts": ["dept_a", "dept_b"]}, user,
        ) is True

    def test_depts_no_match(self):
        user = UserContext(user_id="u1", level="public", dept="dept_c")
        assert check_permission(
            {"level": "public", "depts": ["dept_a", "dept_b"]}, user,
        ) is False

    def test_explicit_users_empty_allowed(self):
        user = UserContext(user_id="u1", level="public")
        assert check_permission(
            {"level": "public", "explicit_users": []}, user,
        ) is True

    def test_explicit_users_match(self):
        user = UserContext(user_id="alice", level="public")
        assert check_permission(
            {"level": "public", "explicit_users": ["alice", "bob"]}, user,
        ) is True

    def test_explicit_users_no_match(self):
        user = UserContext(user_id="charlie", level="public")
        assert check_permission(
            {"level": "public", "explicit_users": ["alice", "bob"]}, user,
        ) is False

    def test_all_rules_combined_pass(self):
        user = UserContext(
            user_id="alice", level="confidential",
            roles=frozenset({"admin"}), dept="dept_a",
        )
        perm = {
            "level": "internal", "roles": ["admin"],
            "depts": ["dept_a"], "explicit_users": ["alice"],
        }
        assert check_permission(perm, user) is True

    def test_all_rules_combined_fail_level(self):
        user = UserContext(
            user_id="alice", level="public",
            roles=frozenset({"admin"}), dept="dept_a",
        )
        perm = {
            "level": "secret", "roles": ["admin"],
            "depts": ["dept_a"], "explicit_users": ["alice"],
        }
        assert check_permission(perm, user) is False


# ── filter_by_permission ──────────────────────────────────────────

class TestFilterByPermission:
    def test_filter_basic(self, db_with_permissions):
        user = UserContext(user_id="u1", level="public")
        candidates = [
            ("e_public", 0.9), ("e_internal", 0.8), ("e_secret", 0.7),
        ]
        filtered = filter_by_permission(candidates, user, db_with_permissions)
        ids = [eid for eid, _ in filtered]
        assert "e_public" in ids
        assert "e_internal" not in ids
        assert "e_secret" not in ids

    def test_filter_admin_access(self, db_with_permissions):
        user = UserContext(
            user_id="admin1", level="secret",
            roles=frozenset({"admin"}), dept="dept_a",
        )
        candidates = [
            ("e_public", 0.9), ("e_internal", 0.8), ("e_secret", 0.7),
            ("e_roles", 0.6), ("e_depts", 0.5), ("e_explicit", 0.4),
        ]
        filtered = filter_by_permission(candidates, user, db_with_permissions)
        ids = {eid for eid, _ in filtered}
        assert "e_public" in ids
        assert "e_internal" in ids
        assert "e_secret" in ids
        assert "e_roles" in ids
        assert "e_depts" in ids
        assert "e_explicit" not in ids

    def test_filter_no_permissions(self, db_with_permissions):
        user = UserContext(user_id="u1", level="public")
        candidates = [("e_no_perm", 0.9)]
        filtered = filter_by_permission(candidates, user, db_with_permissions)
        assert len(filtered) == 1

    def test_filter_empty(self, db_with_permissions):
        user = UserContext(user_id="u1", level="public")
        assert filter_by_permission([], user, db_with_permissions) == []

    def test_zero_unauthorized_recall(self, db_with_permissions):
        user = UserContext(user_id="u1", level="public")
        candidates = [("e_secret", 0.9)]
        filtered = filter_by_permission(candidates, user, db_with_permissions)
        assert len(filtered) == 0


# ── resolve_allowed_kbs ───────────────────────────────────────────

class TestResolveAllowedKbs:
    def test_returns_all_kbs(self, db_with_permissions):
        user = UserContext(user_id="u1", level="public")
        kbs = resolve_allowed_kbs(user, db_with_permissions)
        assert kbs == {"kb1", "kb2"}

    def test_empty_db(self, tmp_path):
        db_path = tmp_path / "empty.db"
        conn = init_db(db_path)
        user = UserContext(user_id="u1", level="public")
        kbs = resolve_allowed_kbs(user, conn)
        assert kbs == set()
        conn.close()