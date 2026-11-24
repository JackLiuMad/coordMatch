"""L1.storage: 存储层（T5）。

PostgreSQL 降级为 SQLite（Python 标准库 sqlite3）。
PG 类型映射：TEXT[] → TEXT(JSON), JSONB → TEXT(JSON), BIT VARYING → BLOB, TIMESTAMP → TEXT。
"""