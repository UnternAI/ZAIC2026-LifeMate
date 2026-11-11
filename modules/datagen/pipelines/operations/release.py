from __future__ import annotations

import argparse
import json
from collections import Counter

from modules.datagen.pipelines.operations import config_from_args


def run(args: argparse.Namespace) -> int:
    from modules.datagen.sft.episodes import ExportError
    from modules.datagen.sft.episodes import load_accepted
    from modules.datagen.sft.episodes import load_tok
    from modules.datagen.sft.episodes import write_text
    from modules.datagen.runtime.paths import resolve_run
    from modules.datagen.sft.episodes.release import Candidate
    from modules.datagen.sft.episodes.release import select_c2
    from modules.datagen.sft.episodes.release import slot_shares
    from modules.datagen.sft.episodes.sessions import export_sessions
    from modules.datagen.sft.episodes.sft import export_sft
    from modules.datagen.checks.episode.batch import BatchView
    from modules.datagen.checks.episode.batch import evaluate_batch
    from modules.datagen.checks.episode.batch import train_behaviour_mix
    from modules.datagen.pipelines.native.runner import parity_report_renderer
    from modules.datagen.sources.curriculum.splits import build_splits
    from modules.datagen.evaluation.native_report.batch import RunView

    cfg = config_from_args(args)
    rd = resolve_run(args.run, cfg)
    if not cfg.pins.parity_receipt:
        print(
            "release: refused, pins.parity_receipt is not set (run `parity` and pin the receipt in the config)"
        )
        return 1
    if not rd.ledger.exists():
        print(f"release: no ledger at {rd.ledger}")
        return 1
    pin = parity_report_renderer(cfg)
    if pin is None:
        print(
            "release: refused, the parity report for pins.parity_receipt was not found, does not hash to it, or "
            "names another renderer than pins.renderer"
        )
        return 1
    r, acc = RunView(rd), load_accepted(rd)
    plan_of = [a["plan_id"] for _, a, _ in r.accepted]
    live = {p for p in acc.slots if p not in acc.dev_synth}
    families: dict[str, str | None] = {}
    sessions: Counter[str] = Counter()
    for plan, st in zip(plan_of, r.stats):
        families.setdefault(plan, st.app_family)
        sessions[plan] += 1
    cands = [
        Candidate(
            p,
            (slot["cell"] or "").split(".")[0],
            slot["cell"] or "",
            families.get(p),
            sessions[p],
        )
        for p, slot in acc.slots.items()
        if slot["case"] == "c2" and p in live
    ]
    c2 = cfg.cases.c2
    chosen = set(select_c2(cands, slot_shares(c2), c2.max_kept_per_app, cfg.run.seed))
    selected = {p for p in live if acc.slots[p]["case"] != "c2"} | chosen
    stats = [st for plan, st in zip(plan_of, r.stats) if plan in selected]
    splits = build_splits(cfg)
    gates = evaluate_batch(
        BatchView(
            cfg=cfg,
            blobs=r.blobs,
            sessions=stats,
            train_mix=train_behaviour_mix(sorted(splits.allowed_ids)),
            target_mix=c2.mix,
        )
    )
    gate_rows = [
        {"name": g.name, "status": g.status, "reason_codes": list(g.reason_codes)}
        for g in gates
    ]
    failed = [g["name"] for g in gate_rows if g["status"] != "pass"]
    doc = {
        "run": rd.root.name,
        "recipe": r.recipe_digest,
        "parity_receipt": cfg.pins.parity_receipt,
        "selected_slots": len(selected),
        "selected_c2_slots": len(chosen),
        "available_c2_slots": len(cands),
        "selected_sessions": len(stats),
        "batch_gates": gate_rows,
    }
    if failed:
        doc["status"] = "refused"
        write_text(
            rd.released / "release.json",
            json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        print(f"release: refused, batch gates not passing: {', '.join(failed)}")
        return 1
    try:
        counts = export_sft(rd, load_tok(cfg), plan_ids=selected, out_dir=rd.released)
        if counts["renderer"] != pin:
            print(
                "release: refused, rows were rendered by a renderer other than the one parity pinned"
            )
            return 1
        doc["sessions"] = export_sessions(
            rd, plan_ids=selected, out_dir=rd.released / "sessions"
        )
    except ExportError as e:
        print(f"release: {e}")
        return 1
    doc |= {
        "status": "released",
        "rows": counts["rows"],
        "per_source_table": counts["per_source_table"],
        "renderer": counts["renderer"],
        "upsampling": {"factor": 1.0},
    }
    write_text(
        rd.released / "release.json",
        json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(f"released {counts['rows']} rows of {len(selected)} slots to {rd.released}")
    return 0
