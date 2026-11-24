"""L0.config: 配置 schema 与默认值。"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path


def get_data_dir() -> Path:
    """返回核心数据目录路径。

    优先使用 coordmatch-data 包（M5 独立化），
    回退到项目根目录的 data/ 目录（向后兼容）。
    """
    try:
        from coordmatch_data import get_data_dir as _get
        return _get()
    except ImportError:
        return Path("./data")


@dataclass
class Config:
    """运行时配置。M1a 阶段最小化。"""

    space_version: str = "v1.0"
    text_norm_version: str = "tn-v1.0"
    data_dir: Path = Path("./data")
    output_dir: Path = Path("./output")
    mvp0_enabled: bool = False
    is_release_build: bool = False
