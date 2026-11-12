from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from modules.datagen.sft.episodes import Admission
from modules.datagen.sft.episodes import ExportError
from modules.datagen.sft.episodes import last_by
from modules.datagen.sft.episodes import load_accepted
from modules.datagen.sft.episodes import read_jsonl
from modules.datagen.sft.episodes import write_jsonl
from modules.datagen.sft.episodes import write_text
import modules.datagen.runtime.episode.rows as harness_rows
from modules.datagen.runtime.paths import RunDir
from modules.datagen.contracts.episodes.persist import DPOPair
from modules.datagen.contracts.episodes.persist import RowMeta
from modules.datagen.contracts.episodes.persist import SFTRow
from modules.datagen.contracts.episodes.persist import to_jsonl

ROW_MAX_TOKENS = 16384


def source_class(source: str, track: str) -> str:

    return f"{'synth' if source == 'c2_synth' else 'train'}_{'asr' if track == 'asr' else 'clean'}"


def export_sft(
    run: RunDir,
    tok: object,
    *,
    sources: Iterable[str] | None = None,
    plan_ids: set[str] | None = None,
    out_dir: Path | None = None,
    max_tokens: int = ROW_MAX_TOKENS,
    admit: Admission = "ledger",
) -> dict:

    out = out_dir or run.root / "export"
    acc = load_accepted(run, admit=admit)
    want = set(sources) if sources is not None else None
    metas = last_by(read_jsonl(run.rows / "rows_meta.jsonl"), lambda m: m["id"])
    sft = {
        r["id"]: r
        for r in last_by(read_jsonl(run.rows / "sft.jsonl"), lambda r: r["id"])
    }
    dropped: Counter[str] = Counter()
    kept: list[tuple[dict, dict]] = []
    for raw in metas:
        meta = RowMeta.model_validate(raw)
        if meta.plan_id not in acc.slots:
            dropped["not_accepted"] += 1
        elif meta.plan_id in acc.dev_synth:
            dropped["dev_synth"] += 1
        elif plan_ids is not None and meta.plan_id not in plan_ids:
            dropped["not_selected"] += 1
        elif want is not None and meta.source not in want:
            dropped["source_filtered"] += 1
        elif meta.id not in sft:
            raise ExportError(f"{meta.id}: rows_meta line without an SFT row")
        else:
            kept.append(
                (
                    SFTRow.model_validate(sft[meta.id]).model_dump(mode="json"),
                    meta.model_dump(mode="json"),
                )
            )
    dropped["orphan_rows"] = len(set(sft) - {m["id"] for m in metas})
    tokens, buckets, by_source, by_track, by_beh, renderers, recipes = (
        [],
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        set(),
        set(),
    )
    final: list[tuple[dict, dict]] = []
    for row, meta in sorted(kept, key=lambda p: p[0]["id"]):
        n = harness_rows.count_tokens(tok, row)
        if n > max_tokens:
            dropped["over_token_limit"] += 1
            continue
        final.append((row, meta))
        tokens.append(n)
        buckets[source_class(meta["source"], meta["track"])] += 1
        by_source[meta["source"]] += 1
        by_track[meta["track"]] += 1
        by_beh[meta["behaviour"]] += 1
        renderers.add(meta["renderer"])
        recipes.add(meta["recipe"])
    if len(renderers) > 1:
        raise ExportError(
            f"rows were rendered by {len(renderers)} different renderers: {sorted(renderers)}"
        )
    write_jsonl(out / "sft.jsonl", (r for r, _ in final))
    write_text(
        out / "rows_meta.jsonl",
        "".join(to_jsonl(RowMeta.model_validate(m)) + "\n" for _, m in final),
    )
    counts = {
        "rows": len(final),
        "by_source": dict(by_source),
        "by_track": dict(by_track),
        "by_behaviour": dict(by_beh),
        "per_source_table": {
            k: buckets.get(k, 0)
            for k in ("train_clean", "train_asr", "synth_clean", "synth_asr")
        }
        | {"upsampled": {"factor": 1.0}},
        "max_tokens": max(tokens, default=0),
        "renderer": next(iter(renderers), None),
        "recipes": sorted(recipes),
        "dropped": dict(dropped),
    }
    write_text(
        out / "counts.json",
        json.dumps(counts, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return counts


def export_dpo(run: RunDir, *, out_dir: Path | None = None) -> dict:

    out = out_dir or run.root / "export"
    acc = load_accepted(run)
    keep = {
        m["id"]
        for m in read_jsonl(run.rows / "rows_meta.jsonl")
        if acc.keeps(m["plan_id"])
    }
    pairs = [
        DPOPair.model_validate(p)
        for p in last_by(read_jsonl(run.rows / "dpo_pairs.jsonl"), lambda p: p["id"])
    ]
    kept = sorted((p for p in pairs if p.id in keep), key=lambda p: p.id)
    write_text(out / "dpo_pairs.jsonl", "".join(to_jsonl(p) + "\n" for p in kept))
    return {"pairs": len(kept), "dropped": len(pairs) - len(kept)}
