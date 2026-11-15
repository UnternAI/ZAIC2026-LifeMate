import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.datagen.checks.episode.episode import no_noop_gate
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.native import canonical_bytes, canonical_hash
from modules.datagen.pipelines.native.ladder import gate_ctx
from modules.datagen.runtime.configuration import CONFIGS, load_config
from modules.datagen.runtime.environments.catalog import CatalogRuntime
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sources.curriculum.blueprint import Answer, Blueprint, execute_blueprint
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.sources.synthetic.apps import Authored, SynthApps
from modules.datagen.world.appspec import AppSpec
from modules.datagen.world.compile import compile_app
from modules.datagen.world.state import WorldSpec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("spec", "world", "blueprint", "cell", "request", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    for flag in ("plan-id", "family-id", "pair-id"):
        p.add_argument("--"+flag, required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("output exists; use a new immutable candidate version")
    materialize(args)


if __name__ == "__main__":
    main()
