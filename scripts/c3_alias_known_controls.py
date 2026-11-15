import argparse
import copy
import json
from pathlib import Path

from modules.datagen.world.semantic_alias import AliasBundleGen, bundle_issues


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    with a.out.open('x') as f:
        for r in controls():
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
    print(json.dumps({'clean': 10, 'plants': 10, 'competition_inputs': 0, 'training_export_forbidden': True}))


if __name__ == '__main__':
    main()
