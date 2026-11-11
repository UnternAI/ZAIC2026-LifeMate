import argparse
import json
from pathlib import Path

from modules.asr.evaluation.cohort import freeze_cohort, guarded_path, read_ids, read_train, sha256_file
from modules.asr.evaluation.confusions import fit_confusions


REPO_ROOT = Path(__file__).resolve().parents[1]


if __name__ == '__main__':
    main()
