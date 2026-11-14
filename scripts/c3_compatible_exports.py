from __future__ import annotations

import argparse
import json
from pathlib import Path

from modules.datagen.runtime.paths import run_layout
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sft.episodes import load_accepted
from modules.datagen.sft.episodes.c3_compatibility import partition_catalogs
from modules.datagen.sft.episodes.renamed import one_sided
from modules.datagen.sft.episodes.split import _accepted_tracks, consistent_cases
from modules.datagen.sources.base import load_case


if __name__ == "__main__":
    raise SystemExit(main())
