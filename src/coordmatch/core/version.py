"""L0.version: 模块版本 + space_version + 兼容性声明。"""

from __future__ import annotations

__version__ = "0.1.0"

# 模块 SemVer
SEMVER = __version__

# data_contract 版本（L0.contract 的 dataclass schema 版本）
DATA_CONTRACT_VERSION = "0.1.0"

# 当前支持的 space_version 列表
SUPPORTED_SPACE_VERSIONS = ["v1.0"]