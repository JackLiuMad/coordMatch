"""L1.matcher.permission: 权限过滤（T9）。

按方案 §6 权限模型（冻结）：
  entry.permissions = {level, roles, depts, explicit_users}
  user_context = {user_id, level, roles, dept}

  放行规则（全部满足）：
    1. user.level >= entry.level
    2. entry.roles 为空 或 user.roles ∩ entry.roles ≠ ∅
    3. entry.depts 为空 或 user.dept ∈ entry.depts
    4. entry.explicit_users 为空 或 user.user_id ∈ entry.explicit_users

  越权召回率 = 0（召回和精排前都过滤）。
"""

from __future__ import annotations
import json
import sqlite3
from dataclasses import dataclass, field


LEVEL_ORDER: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "secret": 3,
}


@dataclass(frozen=True)
class UserContext:
    """用户上下文。"""
    user_id: str
    level: str = "public"
    roles: frozenset[str] = field(default_factory=frozenset)
    dept: str = ""


def check_permission(
    entry_permissions: dict | None,
    user: UserContext,
) -> bool:
    """检查用户是否有权访问条目。

    entry_permissions 为 None 或空 → 公开，放行。
    """
    if not entry_permissions:
        return True

    entry_level = entry_permissions.get("level", "public")
    user_level_val = LEVEL_ORDER.get(user.level, 0)
    entry_level_val = LEVEL_ORDER.get(entry_level, 0)
    if user_level_val < entry_level_val:
        return False

    entry_roles = entry_permissions.get("roles", [])
    if entry_roles and not (set(user.roles) & set(entry_roles)):
        return False

    entry_depts = entry_permissions.get("depts", [])
    if entry_depts and user.dept not in entry_depts:
        return False

    explicit_users = entry_permissions.get("explicit_users", [])
    if explicit_users and user.user_id not in explicit_users:
        return False

    return True


def filter_by_permission(
    candidates: list[tuple[str, float]],
    user: UserContext,
    db_conn: sqlite3.Connection,
) -> list[tuple[str, float]]:
    """按权限过滤候选列表。

    从 DB 查询每个候选的 permissions，过滤掉无权限的。
    """
    if not candidates:
        return []

    entry_ids = [eid for eid, _ in candidates]
    placeholders = ",".join("?" for _ in entry_ids)
    cursor = db_conn.execute(
        f"SELECT entry_id, permissions FROM kb_entry "
        f"WHERE entry_id IN ({placeholders})",
        entry_ids,
    )
    perm_map: dict[str, dict | None] = {}
    for row in cursor:
        eid, perm_json = row[0], row[1]
        perm_map[eid] = json.loads(perm_json) if perm_json else None

    return [
        (eid, score) for eid, score in candidates
        if check_permission(perm_map.get(eid), user)
    ]


def resolve_allowed_kbs(
    user: UserContext, db_conn: sqlite3.Connection,
) -> set[str]:
    """解析用户可访问的知识库 ID 集合。

    简化实现：返回所有 kb_id（权限在条目级过滤）。
    若需要 kb 级权限，可扩展此函数。
    """
    cursor = db_conn.execute("SELECT DISTINCT kb_id FROM kb_entry")
    return {row[0] for row in cursor}