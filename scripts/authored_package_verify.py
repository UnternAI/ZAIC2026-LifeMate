from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.datagen.sft.packages.acceptance import evaluate_acceptance
from modules.datagen.sft.packages.manifest import jsonl
from modules.datagen.sft.packages.verify import verify_package, verify_view


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--selection-identity', help='Current authoritative owner identity, supplied independently')
    parser.add_argument('--integrity-only', action='store_true', help='Exit 0 for local integrity; release_ready remains independent')
    parser.add_argument('--pairs', type=Path, help='Evaluate paired independent-dev scores against the acceptance config')
    parser.add_argument('--tokenizer', type=Path, help='Pinned local tokenizer for maintained request-to-SFT prompt rendering')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    try:
        value = json.loads(args.manifest.read_text())
        render_request = None
        if args.tokenizer:
            from modules.datagen.sft.render import load_template, _render
            tok = load_template(str(args.tokenizer))
            render_request = lambda body: _render(tok, body['messages'], body.get('tools', []), True)
        if args.pairs:
            report = evaluate_acceptance(value, jsonl(args.pairs), args.manifest.parent)
            ok = report['accepted']
        elif value.get('schema') == 'authored_package_view.v1':
            manifests = []
            for source in value['enabled_manifests']:
                path = args.manifest.parent / source
                item = json.loads(path.read_text())
                item['_base'] = str(path.parent.resolve())
                manifests.append(item)
            report = verify_view(manifests, args.manifest.parent, args.selection_identity, render_request=render_request)
            ok = report['integrity_pass'] if args.integrity_only else report['release_ready']
        else:
            report = verify_package(value, args.manifest.parent, args.selection_identity, render_request=render_request)
            ok = report['integrity_pass'] if args.integrity_only else report['release_ready']
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        report = {'integrity_pass': False, 'release_ready': False, 'errors': ['invalid_input:' + type(exc).__name__]}
        ok = False
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.out:
        args.out.write_text(rendered)
    else:
        print(rendered, end='')
    return 0 if ok else 2

if __name__ == '__main__':
    raise SystemExit(main())
