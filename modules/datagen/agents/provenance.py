from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import json
import re

from modules.datagen.contracts.provenance import ProvenanceCheck
from modules.datagen.contracts.provenance import ProvenanceReview
from modules.datagen.contracts.provenance import ProvenanceTrace


def make_provenance_checker(gctx, tools, *, public, track="text"):

    from modules.datagen.checks.episode.provenance import visible_view
    from modules.datagen.checks.episode.provenance import classify_value
    from modules.datagen.checks.episode.provenance import fuzzy_supported
    from modules.datagen.checks.episode.textutil import leaves
    from modules.datagen.agents.lookup import _speech_values

    def checker(capture, prior, proposal):
        call = proposal.call
        tool = tools.get((call or {}).get("name"), {})
        if not call or tool.get("kind") != "write":
            return ProvenanceReview(status="pass", checks=())
        latest = next(
            (
                m.get("content", "")
                for m in reversed(capture.messages)
                if m.get("role") == "user"
            ),
            "",
        )

        def speech(case, selected_track):
            texts = dict(public.texts(track))
            texts[public.utterance.audio] = "\n".join(_speech_values(latest))
            return texts

        context = replace(gctx, speech=speech)
        proposed = SimpleNamespace(
            round=capture.round, note=proposal.note, result=None, call=call
        )
        rollout = SimpleNamespace(track=track, turns=[*prior, proposed])
        view = visible_view(
            SimpleNamespace(public=public), rollout, len(prior), context
        )
        props = (tool.get("parameters") or {}).get("properties") or {}
        checks = []
        for arg, value in (call.get("arguments") or {}).items():
            spec = props.get(arg) or {}
            for path, leaf in leaves(value, arg):
                if leaf is None or leaf == "":
                    continue
                source = classify_value(path, leaf, spec, view)
                if source is not None:
                    kind, locator = source
                    check = ProvenanceCheck(
                        path=path,
                        status="pass",
                        source_kind=kind,
                        evidence_refs=(locator,),
                        reason_code="supported",
                    )
                elif spec.get("x-match") == "fuzzy" and fuzzy_supported(
                    leaf, spec, view, context.cfg.fuzzy_f1_min
                ):
                    check = ProvenanceCheck(
                        path=path,
                        status="pass",
                        source_kind="fuzzy",
                        evidence_refs=("visible_text",),
                        reason_code="supported",
                    )
                elif isinstance(leaf, (int, float)) and not isinstance(leaf, bool):
                    check = ProvenanceCheck(
                        path=path,
                        status="unknown",
                        reason_code="calculation_evidence_gap",
                    )
                else:
                    check = ProvenanceCheck(
                        path=path, status="fail", reason_code="unsupported_literal"
                    )
                checks.append(check)
        status = (
            "fail"
            if any(c.status == "fail" for c in checks)
            else "unknown"
            if any(c.status == "unknown" for c in checks)
            else "pass"
        )
        return ProvenanceReview(status=status, checks=tuple(checks))

    return checker


class ProvenanceBackend:
    def __init__(self, solver, retry, *, checker, record=None):
        if not callable(checker) or not callable(retry):
            raise TypeError("provenance checker and retry must be callable")
        self._solver, self._retry, self._checker, self._record = (
            solver,
            retry,
            checker,
            record,
        )
        self._used = False
        self.turn_gated = solver.turn_gated

    async def decide(self, capture, prior, *, resample):
        original = await self._solver.decide(capture, prior, resample=resample)
        review = self._checker(capture, prior, original)
        selected = original
        outcome = "passed" if review.status == "pass" else "abstained"
        if review.status == "fail":
            if self._used:
                outcome = "exhausted"
            elif not getattr(original, "issues", ()) and getattr(
                original, "finish_reason", None
            ) in ("stop", "tool_calls"):
                self._used = True
                outcome = "fallback"
                fresh = await self._retry(
                    capture, prior, original, review, resample=resample
                )
                if (
                    fresh.call is not None
                    and not fresh.issues
                    and fresh.finish_reason in ("stop", "tool_calls")
                    and fresh.request_sha256
                    and fresh.request_sha256 != original.request_sha256
                    and self._checker(capture, prior, fresh).status == "pass"
                ):
                    selected, outcome = fresh, "handback"
        if self._record is not None:
            self._record(
                ProvenanceTrace(
                    outcome=outcome,
                    original_request_sha256=getattr(original, "request_sha256", None),
                    selected_request_sha256=getattr(selected, "request_sha256", None),
                    review=review,
                )
            )
        return selected
