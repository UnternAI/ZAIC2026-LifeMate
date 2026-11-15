import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import re

from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sources.base import load_case, train_samples
from modules.datagen.sources.synthetic.c3_selection import load_train_catalog, protected_ids, select_app
from modules.datagen.sources.curriculum.splits import read_id_list
from modules.datagen.world.rename import RenameMap


if __name__ == "__main__":
    main()
