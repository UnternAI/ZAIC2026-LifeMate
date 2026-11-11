from __future__ import annotations

import os
import re
import sys

_ENV_PATH = re.compile(r"[^/\\]+_environment[/\\]")
_installed = False


def _zaic_tools_dir() -> str | None:
    mod = sys.modules.get("zaic_tools")
    f = getattr(mod, "__file__", None)
    return os.path.dirname(os.path.realpath(f)) + os.sep if f else None


def _from_zaic_tools() -> bool:
    root = _zaic_tools_dir()
    if root is None:
        return False
    frame = sys._getframe(2)
    while frame is not None:
        if os.path.realpath(frame.f_code.co_filename).startswith(root):
            return True
        frame = frame.f_back
    return False


def _hook(event: str, args: tuple) -> None:
    if (
        event != "open"
        or not args
        or not isinstance(args[0], (str, bytes, os.PathLike))
    ):
        return
    path = os.fsdecode(args[0])
    if _ENV_PATH.search(path) and not _from_zaic_tools():
        raise PermissionError(
            f"datagen: opening {path!r} is forbidden (*_environment/ is off limits; use zaic_tools)"
        )


def install() -> None:

    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
