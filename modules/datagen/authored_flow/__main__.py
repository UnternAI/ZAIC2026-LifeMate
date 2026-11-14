import argparse
import asyncio
import os
from pathlib import Path

from .ledger import Ledger
from .provider import QwenProvider
from .prompts import unsealed
from .station import DEFAULT_TREE


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("write")
    p.add_argument("--root", required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--families", nargs="+")
    choice.add_argument("--unsealed", action="store_true")
    p.add_argument("--topup", choices=["B6","B7"], default="B6")
    p.add_argument("--tree", default=str(DEFAULT_TREE))
    p.add_argument("--pin")
    p.add_argument("--review-rules")
    p.add_argument("--notes")
    p.add_argument("--out")
    p.add_argument("--width", type=int, default=200)
    p.add_argument("--families-at-once", type=int, default=3)
    p.add_argument("--repair-rounds", type=int, choices=range(3), default=2)
    p.add_argument("--review-votes", type=int, default=2)
    p.add_argument("--no-seal", action="store_true")
    p.add_argument("--model", default=os.environ.get("QWEN_AUTHOR_MODEL") or os.environ.get("QWEN_REVIEW_MODEL","qwen4-max-preview"))
    p.add_argument("--think", type=int, default=int(os.environ.get("API_AUTHOR_THINK","16000")))
    p.add_argument("--per-key", type=int, default=64)
    p.add_argument("--start-rate", type=float, default=60, help="starts per ten seconds per key")
    return ap


async def run(args):
    from modules.datagen.pipelines.authored_flow.workflow import AuthoredFlowWorkflow
    args.root = str(Path(args.root).resolve())
    args.out = str(Path(args.out).resolve()) if args.out else str(Path(args.root)/"api_author")
    args.notes_text = Path(args.notes).read_text(encoding="utf-8").strip() if args.notes else ""
    args.review_rules_text = Path(args.review_rules).read_text(encoding="utf-8").strip() if args.review_rules else ""
    if args.unsealed:
        args.families = unsealed(Path(args.root), args.topup)
    args.families = list(dict.fromkeys(args.families or []))
    if not args.families or args.width < 1 or args.families_at_once < 1 or args.review_votes < 1:
        raise ValueError("nonempty families and positive widths/votes required")
    ledger = Ledger(Path(args.out)/"ledger.sqlite")
    provider = QwenProvider(ledger, width=args.width, per_key=args.per_key, start_rate=args.start_rate, model=args.model, think=args.think)
    try:
        return await AuthoredFlowWorkflow(args, ledger, provider).run()
    finally:
        await provider.aclose()
        ledger.close()


def main():
    asyncio.run(run(parser().parse_args()))


if __name__ == "__main__":
    main()
