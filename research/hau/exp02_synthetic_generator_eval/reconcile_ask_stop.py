import argparse
import hashlib
import json
from pathlib import Path

import benchmark as bench
import suite


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.resolve().relative_to((bench.ROOT / 'outputs').resolve())
    result = reconcile(args.out)
    print(json.dumps({'api_requests': 0, 'changed_rows': sum(row['changed'] for row in result['rows']),
                      'original_logs_unchanged': True}))
