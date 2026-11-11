from __future__ import annotations

import argparse
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, action="append", required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--frozen-run", type=Path, help="rerun the exact 20 previously evaluated inputs")
    parser.add_argument("--challenge-case", action="append", nargs=5, default=[],
                        metavar=("RUN", "PLAN_ID", "CASE_ID", "TRACK", "GROUP"),
                        help="add an immutable historical case and track to the separate challenge cohort")
    parser.add_argument("--challenge-assets", type=Path, help="verified app assets for a historical source run")
    parser.add_argument("--prompt-ab", action="store_true", help="compare current and tuned blind prompts")
    parser.add_argument("--confirmation", action="store_true", help="author the four fresh confirmation families")
    parser.add_argument("--completion-ab", action="store_true", help="review two Completion pairs on new synthetic apps")
    parser.add_argument("--lookup-ab", type=Path, help="review Completion with or without lookup retry on a frozen run")
    parser.add_argument("--lookup-extended", action="store_true", help="use the 33-unit four-app confirmation run")
    parser.add_argument("--lookup-tuned", action="store_true",
                        help="use TUNED with Completion and lookup retry in the extended treatment")
    parser.add_argument("--lookup-grounding", action="store_true",
                        help="compare prefix-only lookup retry with schema-grounded query recovery")
    parser.add_argument("--efficiency-ab", action="store_true",
                        help="compare grounded baseline with bounded read review and closing repair")
    parser.add_argument("--insights-ab", action="store_true",
                        help="compare efficient baseline, folded-query repair and evidence-compiled prompts")
    parser.add_argument("--protocol-ab", action="store_true",
                        help="compare expert prompts with feedback on existing protocol resamples")
    parser.add_argument("--shadow-vet", action="store_true", help="compare vetters on verified blind decisions")
    parser.add_argument("--assisted-ab", action="store_true", help="exercise the tuned feedback graph separately")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        from .workflows.pilot import run_cli
    except ModuleNotFoundError as error:
        if error.name != "lmgen":
            raise
        parser.error("The pinned lmgen runtime is required. Add its package root to PYTHONPATH. "
                     "See modules/datagen/thinking/README.md for the runtime contract.")
    return run_cli(args, parser)
