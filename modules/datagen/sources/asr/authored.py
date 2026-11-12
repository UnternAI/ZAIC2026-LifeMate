from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Literal
from typing import Sequence
from typing import get_args

from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.native import Digest

if TYPE_CHECKING:
    from modules.datagen.contracts.episodes.work import Utterance
    from modules.datagen.sources.asr.base import SpeechRender
    from modules.datagen.sources.authored.pack import PackIssue

ErrorKind = Literal[
    "tone",
    "near_homophone",
    "name_foreign",
    "number_word",
    "dropped",
    "inserted",
    "split_merge",
    "other",
]
UttRole = Literal["final", "history"]


class AsrErrorGen(Contract):


    kind: ErrorKind
    hyp: Literal["main", "alt_whisper", "both"]
    clean: str
    heard: str


class AsrHypsGen(Contract):


    clean_sha: Digest
    main: str
    alt_whisper: str
    errors: tuple[AsrErrorGen, ...] = ()


FINAL_MAX_WER_MAIN = 0.30
FINAL_MAX_WER_ALT = 0.40
HISTORY_MAX_WER_MAIN = 0.40
HISTORY_SHORT_TOKENS = 5
HISTORY_SHORT_MAX_EDITS = 2

MAX_SLOTS = 6
MAX_SLOT_WIDTH = 4


BAND_WER_MAIN = (0.035, 0.09)
BAND_WER_ALT = (0.06, 0.14)
BAND_ANY_ERROR_MAIN = (0.40, 0.70)
BAND_ANY_ERROR_ALT = (0.55, 0.85)
BAND_DIFF_SHARE = (0.55, 0.80)


BAND_ALT_RESCUE = (0.08, 0.15)

MAX_KIND_TVD = 0.20
MIN_PROFILE_ITEMS = 40


def clean_sha(text: str) -> str:

    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


def _hyps_dict(h: AsrHypsGen) -> dict[str, str | None]:

    return {"main": h.main, "alt_whisper": h.alt_whisper or None}


class AuthoredChannel:


    name = "authored"

    def __init__(self, final: AsrHypsGen, history: Sequence[AsrHypsGen]):
        self.final = final
        self.history = tuple(history)

    def render(
        self,
        utt: Utterance,
        history_texts: Sequence[str],
        seed: int,
        *,
        history_audio: Sequence[str] = (),
    ) -> SpeechRender:

        from modules.datagen.sources.asr.base import AsrCacheMiss
        from modules.datagen.sources.asr.base import make_render
        from modules.datagen.sources.asr.base import render_block
        from modules.datagen.sources.asr.base import to_spoken

        if self.final.clean_sha != clean_sha(utt.audio_text):
            raise AsrCacheMiss(f"authored final: clean_sha mismatch for {utt.audio}")
        if len(self.history) != len(history_texts):
            raise AsrCacheMiss(
                f"authored history: {len(self.history)} line sets for {len(history_texts)} user turns"
            )
        for k, (h, text) in enumerate(zip(self.history, history_texts)):
            if h.clean_sha != clean_sha(text):
                raise AsrCacheMiss(f"authored history[{k}]: clean_sha mismatch")
        hist = tuple(render_block(_hyps_dict(h), history=True)[0] for h in self.history)
        return make_render(_hyps_dict(self.final), hist, to_spoken(utt.audio_text))


def _issue(code: str, message: str) -> PackIssue:
    from modules.datagen.sources.authored.pack import PackIssue

    return PackIssue(path="", code=code, message=message)


def _tokens(text: str) -> list[str]:

    from modules.datagen.sources.asr.base import speech_modules
    from modules.datagen.sources.asr.base import to_spoken

    _, tn, _ = speech_modules()
    return tn.norm(to_spoken(text))


def edits(clean: str, hyp: str) -> tuple[int, int]:

    from modules.datagen.sources.asr.noise_fit import _edits

    ref = _tokens(clean)
    return _edits(ref, _tokens(hyp))[0], len(ref)


def _one_line(text: str) -> bool:
    return bool(text.strip()) and len(text.splitlines()) == 1


def _main_format(m: str) -> list[PackIssue]:

    if not _one_line(m):
        return [_issue("H1_main_format", "main must be one non-empty line")]
    out = []
    if m != unicodedata.normalize("NFC", m):
        out.append(_issue("H1_main_format", "main must be NFC-normalised"))
    if m != m.lower():
        out.append(_issue("H1_main_format", "main must be lowercase"))
    if any(c.isdigit() for c in m):
        out.append(_issue("H1_main_format", "main has a digit: write numbers as words"))
    if any(not (c.isalpha() or c.isdigit() or c == " ") for c in unicodedata.normalize("NFC", m)):
        out.append(_issue("H1_main_format", "main has punctuation or a symbol"))
    if m != m.strip() or "  " in m:
        out.append(_issue("H1_main_format", "main has leading, trailing or double spaces"))
    return out


def _render(hyps: AsrHypsGen, clean: str) -> SpeechRender:
    from modules.datagen.sources.asr.base import make_render
    from modules.datagen.sources.asr.base import to_spoken

    return make_render(_hyps_dict(hyps), (), to_spoken(clean))


def _literal_in(value: str, text: str) -> bool:

    v = unicodedata.normalize("NFC", value).casefold().strip()
    t = unicodedata.normalize("NFC", text).casefold()
    return bool(v) and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", t) is not None


def _said(value: str, clean: str, now_year: int | None) -> bool:

    from modules.datagen.sources.asr.base import make_render
    from modules.datagen.sources.asr.base import survives
    from modules.datagen.sources.asr.base import to_spoken

    r = make_render({"main": to_spoken(clean), "alt_whisper": clean}, (), clean)
    return survives(value, r, now_year=now_year) is not None or _literal_in(value, clean)


def validate_hyps(
    clean: str,
    hyps: AsrHypsGen,
    *,
    role: UttRole,
    must_say: Sequence[str] = (),
    hidden: Sequence[str] = (),
    now_year: int | None = None,
) -> list[PackIssue]:

    from modules.datagen.sources.asr.base import block_format
    from modules.datagen.sources.asr.base import render_block
    from modules.datagen.sources.asr.base import speech_modules
    from modules.datagen.sources.asr.base import survives

    if role not in get_args(UttRole):
        raise ValueError(f"role must be 'final' or 'history', not {role!r}")
    out = _main_format(hyps.main) + _alt_format(hyps.alt_whisper)
    if hyps.clean_sha != clean_sha(clean):
        out.append(_issue("clean_sha", "clean_sha does not match the utterance text"))

    if unicodedata.normalize("NFC", hyps.main) == unicodedata.normalize("NFC", clean):
        out.append(_issue("H2_copy", "main is the clean written text copied byte for byte"))
    if any(i.code.startswith("H1_") for i in out):
        return out


    e_main, n_ref = edits(clean, hyps.main)
    w_main = e_main / max(1, n_ref)
    if role == "final":
        w_alt = edits(clean, hyps.alt_whisper)[0] / max(1, n_ref)
        if w_main > FINAL_MAX_WER_MAIN:
            out.append(_issue("H3_wer_main", f"main WER {w_main:.2f} > {FINAL_MAX_WER_MAIN}"))
        if w_alt > FINAL_MAX_WER_ALT:
            out.append(_issue("H3_wer_alt", f"alt_whisper WER {w_alt:.2f} > {FINAL_MAX_WER_ALT}"))
    else:
        short_ok = n_ref < HISTORY_SHORT_TOKENS and e_main <= HISTORY_SHORT_MAX_EDITS
        if w_main > HISTORY_MAX_WER_MAIN and not short_ok:
            out.append(
                _issue(
                    "H3_wer_main",
                    f"history main WER {w_main:.2f} > {HISTORY_MAX_WER_MAIN} ({e_main} edits)",
                )
            )


    r = _render(hyps, clean)
    for v in must_say:
        if survives(v, r, now_year=now_year) is None:
            out.append(_issue("H4_survival", f"value {v!r} is lost in main, alt and the diff"))


    lines = f"{hyps.main}\n{hyps.alt_whisper}"
    for v in map(str, hidden):
        if not v.strip() or _said(v, clean, now_year):
            continue
        if survives(v, r, now_year=now_year) is not None or _literal_in(v, lines):
            out.append(_issue("H5_leak", f"hidden value {v!r} appears in a line"))


    if role == "final":
        us, _, _ = speech_modules()
        slots = us.build({k: v for k, v in _hyps_dict(hyps).items() if v is not None})["slots"]
        if len(slots) > MAX_SLOTS:
            out.append(_issue("H6_slots", f"{len(slots)} diff slots > {MAX_SLOTS}"))
        wide = [
            s["id"]
            for s in slots
            if max(len(o.split()) for o in s["options"].values()) > MAX_SLOT_WIDTH
        ]
        if wide:
            out.append(
                _issue("H6_slot_width", f"slots {', '.join(wide)} wider than {MAX_SLOT_WIDTH} tokens")
            )
        fmt = block_format(r)
    else:
        fmt = block_format(replace(r, block=render_block(_hyps_dict(hyps), history=True)[0]))
    if fmt.status != "pass":
        out.append(_issue("H6_block_format", "block does not parse back to the same bytes"))
    return out


def _slot_bin(n: int) -> str:
    return str(n) if n < 4 else ">=4"


def _side(items: list[tuple[str, AsrHypsGen]]) -> dict:

    from modules.datagen.sources.asr.base import render_block

    ref = e_main = e_alt = any_main = any_alt = with_slot = 0
    hist: Counter = Counter()
    for clean, h in items:
        em, n = edits(clean, h.main)
        ea, _ = edits(clean, h.alt_whisper)
        ref, e_main, e_alt = ref + n, e_main + em, e_alt + ea
        any_main += em > 0
        any_alt += ea > 0
        slots = render_block(_hyps_dict(h))[1]
        with_slot += slots > 0
        hist[_slot_bin(slots)] += 1
    n_items = max(1, len(items))
    return {
        "n": len(items),
        "ref_tokens": ref,
        "wer_main": e_main / max(1, ref),
        "wer_alt": e_alt / max(1, ref),
        "any_error_main": any_main / n_items,
        "any_error_alt": any_alt / n_items,
        "diff_share": with_slot / n_items,
        "slot_hist": {b: hist[b] / n_items for b in ("0", "1", "2", "3", ">=4")},
    }


def _kind_mix(hs: Sequence[AsrHypsGen], side: str) -> tuple[dict[str, float], int]:
    c: Counter = Counter(e.kind for h in hs for e in h.errors if e.hyp in (side, "both"))
    total = sum(c.values())
    return {k: c[k] / total if total else 0.0 for k in get_args(ErrorKind)}, total


def _tvd(p: dict[str, float], q: dict[str, float]) -> float:

    zq = sum(q.values())
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0) / zq) for k in set(p) | set(q))


def _declared_coverage(items: Sequence[tuple[str, AsrHypsGen]]) -> float | None:

    wrong = [h for c, h in items if edits(c, h.main)[0] > 0]
    if not wrong:
        return None
    return sum(any(e.hyp in ("main", "both") for e in h.errors) for h in wrong) / len(wrong)


def _alt_rescue(finals: list[tuple[str, AsrHypsGen]], values: list[Sequence[str]]) -> dict:

    from modules.datagen.sources.asr.base import survives

    where: Counter = Counter()
    for (clean, h), vs in zip(finals, values):
        r = _render(h, clean)
        for v in vs:
            where[survives(v, r) or "lost"] += 1
    rescued = where["alt_whisper"] + where["diff"]
    readable = where["main"] + rescued
    return {
        "values_main": where["main"],
        "values_rescued": rescued,
        "values_lost": where["lost"],
        "alt_rescue_share": rescued / readable if readable else None,
    }


def profile(
    items: Sequence[tuple[str, AsrHypsGen, str]],
    *,
    values: Sequence[Sequence[str]] | None = None,
) -> dict:

    from modules.datagen.sources.asr.base import classify
    from modules.datagen.sources.asr.base import to_spoken

    if values is not None and len(values) != len(items):
        raise ValueError(f"values has {len(values)} entries for {len(items)} items")
    bad = {role for _, _, role in items} - set(get_args(UttRole))
    if bad:
        raise ValueError(f"unknown utterance role(s) {sorted(bad)}")
    finals = [(c, h) for c, h, role in items if role == "final"]
    history = [(c, h) for c, h, role in items if role == "history"]
    out = _side(finals)
    out["history"] = _side(history)
    pat = Counter(classify(h.main, h.alt_whisper, to_spoken(c)) for c, h in finals)
    out["pattern"] = {k: v / max(1, len(finals)) for k, v in sorted(pat.items())}
    every = [(c, h) for c, h, _ in items]
    mix_main, n_main = _kind_mix([h for _, h in every], "main")
    mix_alt, n_alt = _kind_mix([h for _, h in every], "alt_whisper")
    out["kind_mix_main"], out["declared_errors_main"] = mix_main, n_main
    out["kind_mix_alt"], out["declared_errors_alt"] = mix_alt, n_alt
    out["kind_tvd_main"] = _tvd(mix_main, TRAIN_KIND_MIX_MAIN) if n_main else 1.0
    out["declared_coverage_main"] = _declared_coverage(every)
    if values is None:
        out["alt_rescue_share"] = None
    else:
        final_values = [list(map(str, vs)) for vs, (_, _, role) in zip(values, items) if role == "final"]
        out.update(_alt_rescue(finals, final_values))
    return out


def _band(code: str, value: float, band: tuple[float, float]) -> list[PackIssue]:
    lo, hi = band
    if lo <= value <= hi:
        return []
    return [_issue(code, f"{value:.3f} outside the band [{lo}, {hi}]")]


def profile_issues(p: dict, *, min_items: int = MIN_PROFILE_ITEMS) -> list[PackIssue]:

    if p["n"] < min_items:
        return [
            _issue("too_few", f"{p['n']} final utterances < {min_items}: set-level bands not checked")
        ]
    out = (
        _band("wer_main", p["wer_main"], BAND_WER_MAIN)
        + _band("wer_alt", p["wer_alt"], BAND_WER_ALT)
        + _band("any_error_main", p["any_error_main"], BAND_ANY_ERROR_MAIN)
        + _band("any_error_alt", p["any_error_alt"], BAND_ANY_ERROR_ALT)
        + _band("diff_share", p["diff_share"], BAND_DIFF_SHARE)
    )
    if not p["declared_errors_main"]:
        out.append(_issue("kind_mix", "no main error declared in `errors`: mix cannot be checked"))
    elif p["kind_tvd_main"] > MAX_KIND_TVD:
        out.append(
            _issue(
                "kind_mix",
                f"main error-kind mix TVD {p['kind_tvd_main']:.3f} > {MAX_KIND_TVD} vs train",
            )
        )
    if p.get("alt_rescue_share") is not None:
        out += _band("alt_rescue", p["alt_rescue_share"], BAND_ALT_RESCUE)
    return out
