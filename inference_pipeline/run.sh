#!/bin/bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-/data}"
RESULT_DIR="${RESULT_DIR:-/result}"
if [ -z "${PYTHON:-}" ]; then
    if command -v python >/dev/null 2>&1; then PYTHON=python; else PYTHON=python3; fi
fi
AGENT="${AGENT:-modules.agent.lifemate:LifeMateAgent}"
export ASR_PROVIDER="${ASR_PROVIDER:-modules.asr.provider:EnsembleASRProvider}"
cd "$(dirname "$0")/.."   # repo root

resolved=$("$PYTHON" -c '
import sys
from pathlib import Path
from inference_pipeline.mount import resolve_data_mount
root, split = resolve_data_mount(Path(sys.argv[1]))
print(root)
print(split)
' "$DATA_DIR")
root=${resolved%%$'\n'*}
split=${resolved#*$'\n'}

mkdir -p "$RESULT_DIR"
echo "split=$split root=$root agent=$AGENT"
start=$(date +%s)
cmd=("$PYTHON" -m inference_pipeline.run --split "$split" --agent "$AGENT" --out "$RESULT_DIR/submission.jsonl")
if [ -n "${LIMIT:-}" ]; then
    cmd+=(--limit "$LIMIT")
fi
DATA_ROOT="$root" "${cmd[@]}"
echo "total $(( $(date +%s) - start ))s"

PYTHONPATH="$root/$split" "$PYTHON" -m zaic_tools --split "$split" --root "$root" --validate "$RESULT_DIR/submission.jsonl" || true
