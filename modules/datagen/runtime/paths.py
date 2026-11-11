from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.datagen.runtime.configuration import Config

REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / "configs" / "datagen"
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class RunDir:


    root: Path
    ledger: Path
    blobs: Path
    apps: Path
    sessions: Path
    rows: Path
    report: Path
    released: Path
    pack: Path
    events: Path

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    def make(self) -> None:

        for d in (
            self.root,
            self.blobs,
            self.apps,
            self.sessions,
            self.rows,
            self.report,
            self.released,
            self.pack,
        ):
            d.mkdir(parents=True, exist_ok=True)


def run_layout(root: Path) -> RunDir:

    return RunDir(
        root=root,
        ledger=root / "ledger.sqlite",
        blobs=root / "blobs",
        apps=root / "apps",
        sessions=root / "sessions",
        rows=root / "rows",
        report=root / "report",
        released=root / "released",
        pack=root / "pack",
        events=root / "events.jsonl",
    )


def run_dir(cfg: Config, name: str | None = None, create: bool = False) -> RunDir:

    name = name or cfg.run.name
    if not _RUN_NAME.match(name):
        raise ValueError(f"bad run name {name!r}")
    rd = run_layout(out_root(cfg) / f"datagen_{name}")
    if create:
        rd.make()
    return rd


def out_root(cfg: Config) -> Path:

    out = Path(cfg.run.out_root).expanduser()
    return out if out.is_absolute() else REPO / out


def denylist_path(cfg: Config) -> Path:

    return out_root(cfg) / "datagen_denylist" / "denylist.json"


def resolve_run(run: str, cfg: Config) -> RunDir:

    return (
        run_layout(Path(run).expanduser().resolve())
        if "/" in run
        else run_dir(cfg, run)
    )
