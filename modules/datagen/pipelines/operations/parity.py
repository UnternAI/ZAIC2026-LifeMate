from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

from modules.datagen.pipelines.operations import config_from_args
from modules.datagen.contracts.episodes.work import ASK_TOOL

if TYPE_CHECKING:
    from collections.abc import Container

    from modules.datagen.runtime.configuration import Config
    from modules.datagen.runtime.episode.adapter import RenderSpec
    from modules.datagen.contracts.episodes.work import PublicSession
    from modules.datagen.contracts.episodes.work import Track


_MAX_MISMATCHES = 20


def excluded_ids(cfg: Config) -> set[str]:

    from modules.datagen.runtime.paths import REPO

    out: set[str] = set()
    for rel in cfg.splits.exclude_ids:
        p = REPO / rel
        if not p.is_file():
            if "holdout_0" in rel:
                raise FileNotFoundError(f"holdout list missing: {p}")
            continue
        out |= {
            line.strip()
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    return out


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_oracle(
    path: Path, track: Track, n_ids: int, exclude: set[str], train_ids: Container[str]
) -> dict[str, dict[str, list]]:

    out: dict[str, dict[str, list]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = _ID_RE.match(line)
            if m and (
                m.group(1) in exclude
                or m.group(1) not in train_ids
                or (m.group(1) not in out and len(out) >= n_ids)
            ):
                continue
            r = json.loads(line)
            if (
                r["id"] in exclude
                or r["id"] not in train_ids
                or (r["id"] not in out and len(out) >= n_ids)
            ):
                continue
            prompt = r["segments"][0][0]
            if ("<user_speech>" in prompt) != (track == "asr"):
                continue
            out.setdefault(r["id"], {})[_sha1(prompt)] = r["segments"]
    return out


def oracle_note(segments: list) -> str | None:

    if len(segments) != 2:
        return None
    note, sep, _ = segments[1][0].partition("\n</think>\n\n")
    return note if sep else None


def parity_track(
    tok,
    spec: RenderSpec,
    oracle: dict[str, dict[str, list]],
    samples: dict[str, dict],
    catalog: dict,
    asr_cache: dict[str, str] | None,
) -> dict:

    from common.env import new_env
    from common.scoring import gold_hash
    import modules.datagen.runtime.episode.rows as rows
    from modules.datagen.runtime.episode.adapter import HarnessAgent
    from modules.datagen.runtime.episode.adapter import TokenizerLLM
    from modules.datagen.runtime.episode.adapter import final_text
    from modules.datagen.runtime.episode.adapter import tool_map_from_catalog
    from modules.datagen.contracts.episodes.work import Turn

    stop_text, tool_map, llm = (
        final_text(),
        tool_map_from_catalog(catalog),
        TokenizerLLM(tok),
    )
    c: collections.Counter = collections.Counter()
    bad: list[dict] = []
    for sid, by_sha in oracle.items():
        x = samples[sid]
        env = new_env("train", sid)
        agent = HarnessAgent(spec, tool_map, llm_stub=llm)
        h = agent.start(public_session(x, spec.track, catalog, asr_cache), env)
        gold, used, k = x["label"]["tool_calls"], set(), 0
        while not agent.done(h):
            cap = agent.capture(h)
            segs = by_sha.get(cap.prompt_sha1)
            note = oracle_note(segs) if segs else None
            call = gold[k] if k < len(gold) else None
            content = "" if call else stop_text["done" if gold else "no_call"]
            calls = [(call["name"], call["arguments"])] if call else None
            text = rows.render_target(
                tok, cap.messages, cap.tools, content, calls, note
            )
            c["rounds"] += 1
            if segs is None:
                c["rounds_without_oracle"] += 1
            else:
                used.add(cap.prompt_sha1)
                turn = Turn(
                    round=cap.round,
                    capture_sha1=cap.prompt_sha1,
                    request_sha256=None,
                    raw_message=None,
                    reasoning=None,
                    note=note,
                    thinking_source="teacher_inline" if note else "none",
                    call=call,
                    student_text=text,
                    validate=None,
                    result=None,
                    resample_reasons=(),
                    served_model=None,
                    usage=None,
                    finish_reason=None,
                )
                mine = rows.make_row(tok, sid, cap, turn)["segments"]
                if mine == segs:
                    c["row_equal"] += 1
                else:
                    c["row_diff"] += 1
                    bad.append(
                        {
                            "id": sid,
                            "round": cap.round,
                            "what": "target",
                            "mine": mine[-1][0][-300:],
                            "oracle": segs[-1][0][-300:],
                        }
                    )
            agent.step(h, text)
            k += 1
        expected = len(gold) + (0 if gold and gold[-1]["name"] == ASK_TOOL else 1)
        c["gold_steps_unreached"] += max(0, expected - k)
        c["oracle_rows"] += len(by_sha)
        c["oracle_unmatched"] += len(by_sha) - len(used)
        c["replay_hash_ok"] += env.get_state_hash() == gold_hash("train", x)
    n = c["oracle_rows"]
    return {
        "ids": len(oracle),
        **{
            k: c[k]
            for k in (
                "oracle_rows",
                "row_equal",
                "row_diff",
                "oracle_unmatched",
                "rounds",
                "rounds_without_oracle",
                "gold_steps_unreached",
                "replay_hash_ok",
            )
        },
        "byte_equal_rate": c["row_equal"] / n if n else 0.0,
        "mismatches": bad[:_MAX_MISMATCHES],
        "id_list": sorted(oracle),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
