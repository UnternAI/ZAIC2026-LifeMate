from __future__ import annotations

import tempfile
from pathlib import Path


def resolve_data_mount(data_dir: Path) -> tuple[Path, str]:

    data_dir = Path(data_dir)
    direct = sorted(data_dir.glob("*_tools_catalog.json"))
    nested = [] if direct else sorted(
        path for directory in data_dir.iterdir()
        if not directory.name.endswith("_environment") and directory.is_dir()
        for path in directory.glob("*_tools_catalog.json") if path.is_file()
    )
    catalog = (direct or nested or [None])[0]
    if catalog is None:
        raise FileNotFoundError(f"no *_tools_catalog.json under {data_dir}")
    split_dir = catalog.parent
    split = catalog.name[: -len("_tools_catalog.json")]
    if split_dir.name == split:
        return split_dir.parent.resolve(), split
    root = Path(tempfile.mkdtemp(prefix="zac-mount-"))
    (root / split).symlink_to(split_dir.resolve())
    return root.resolve(), split
