import itertools
import json as _json
import logging
import os
import random
import sys
import threading
import time
import types
import unittest
from collections import defaultdict, deque
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from modules.agent.v75 import V75Config, backend as tri_backend
from modules.agent.v75.contract import decoder
from modules.agent.v75.local_eval import RemoteBackend
from modules.llm import vllm_local

THINK = "</think>"

LOOPS = ((12, 4, 512), (2, 3, 20), (3, 4, 40), (4, 2, 64))


def old_repeated_ngram_vllm_local(ids, n, k, window, start=0):
    occurrences = defaultdict(deque)
    for i in range(n - 1, len(ids)):
        q = occurrences[tuple(ids[i - n + 1:i + 1])]
        q.append(i - n + 1)
        while q and q[0] < i - window + 1:
            q.popleft()
        if i >= start and len(q) >= k:
            return dict(detected_at=i + 1, repeat_start=q[0], kth_start=q[k - 1], n=n, k=k, w=window)
    return None


def old_repeated_ngram_backend(ids, n, k, window, start=0):
    occurrences = defaultdict(deque)
    for i in range(n - 1, len(ids)):
        q = occurrences[tuple(ids[i - n + 1:i + 1])]
        q.append(i - n + 1)
        while q and q[0] < i - window + 1:
            q.popleft()
        if i >= start and len(q) >= k:
            return dict(detected_at=i + 1, repeat_start=q[0], kth_start=q[-1], n=n, k=k, w=window)
    return None


def old_vllm_local_segment(tok, out, hist, n, k, w):
    prefix = list(hist or [])
    ids = prefix + list(out.token_ids)
    loop = old_repeated_ngram_vllm_local(ids, n, k, w, start=len(prefix))
    if loop and "</think>" not in tok.decode(ids[:loop["detected_at"]], skip_special_tokens=False):
        ids = ids[:loop["detected_at"]]
        text = tok.decode(ids[len(prefix):], skip_special_tokens=False)
        return {"text": text, "ids": ids, "loop": loop}
    return {"text": out.text, "ids": ids, "loop": None}


def old_backend_segment(tok, out, hist, n, k, w):
    history = list(hist or [])
    ids = history + list(out.token_ids)
    loop = old_repeated_ngram_backend(ids, n, k, w, start=len(history))
    if loop:
        generated = ids[len(history):loop["detected_at"]]
        text = tok.decode(generated, skip_special_tokens=False)
        if "</think>" in text:
            loop = None
        else:
            return {"text": text, "ids": ids[:loop["detected_at"]], "loop": loop}
    return {"text": out.text, "ids": ids, "loop": None}


class Kind(Enum):
    CUMULATIVE = 0
    DELTA = 1
    FINAL_ONLY = 2


class SamplingParams:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.output_kind = Kind.CUMULATIVE


@contextmanager
def fake_vllm(with_output_kind=True):
    root = types.ModuleType("vllm")
    root.SamplingParams = SamplingParams
    sub = types.ModuleType("vllm.sampling_params")
    if with_output_kind:
        sub.RequestOutputKind = Kind
    root.sampling_params = sub
    with patch.dict(sys.modules, {"vllm": root, "vllm.sampling_params": sub}):
        yield


class FakeRequest:
    def __init__(self, model, tok, prompt_ids, max_tokens, stop, cached=0):
        self.model, self.tok, self.prompt_ids = model, tok, list(prompt_ids)
        self.max_tokens, self.stop, self.cached = max_tokens, stop, cached
        self.tokens, self.finished, self.finish_reason = [], False, None

    def advance(self, m):
        new = []
        while not self.finished and len(new) < m:
            token = self.model.next_token(self.prompt_ids, self.tokens)
            if token is None:
                self.finished, self.finish_reason = True, "stop"
                break
            self.tokens.append(token)
            new.append(token)
            if self.stop and any(s in self.tok.decode(self.tokens) for s in self.stop):
                self.finished, self.finish_reason = True, "stop"
            elif len(self.tokens) >= self.max_tokens:
                self.finished, self.finish_reason = True, "length"
        return new

    def output(self, request_id):
        completion = SimpleNamespace(token_ids=list(self.tokens), text=self.tok.decode(self.tokens),
                                     finish_reason=self.finish_reason)
        return SimpleNamespace(request_id=request_id, prompt_token_ids=list(self.prompt_ids), outputs=[completion],
                               finished=self.finished, num_cached_tokens=self.cached)


class FakeLLM:
    def __init__(self, model, tok, chunk=1):
        self.tok, self.llm_engine = tok, FakeEngine(model, tok, chunk)
        self.request_counter = itertools.count()

    def get_tokenizer(self):
        return self.tok


class FakeStream:
    def __init__(self, req, tok):
        self.req, self.tok = req, tok

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass


def full_output(model, tok, prompt, max_tokens, stop):
    req = FakeRequest(model, tok, tok.encode(prompt), max_tokens, stop)
    while not req.finished:
        req.advance(1)
    return req.output("ref").outputs[0]


def tri_local_backend(model, tok, chunk=1):
    backend = tri_backend.LocalBackend.__new__(tri_backend.LocalBackend)
    backend.tok, backend.llm, backend._sampling = tok, FakeLLM(model, tok, chunk), {}
    backend.thinking, backend.workers, backend.seed, backend.body = True, 1, 0, {"max_tokens": 1536}
    return backend


class LoopDetectorTests(unittest.TestCase):
    def test_detector_equals_both_old_functions_on_random_ids(self):
        rng = random.Random(7)
        for _ in range(3000):
            ids = [rng.randrange(rng.randint(2, 5)) for _ in range(rng.randint(0, 120))]
            n, k, w = rng.randint(1, 4), rng.randint(2, 5), rng.randint(4, 60)
            start = rng.randint(0, len(ids))
            self.assertEqual(vllm_local.repeated_ngram(ids, n, k, w, start, vllm_local.LOOP_CUT_LEGACY),
                             old_repeated_ngram_vllm_local(ids, n, k, w, start))
            self.assertEqual(vllm_local.repeated_ngram(ids, n, k, w, start, vllm_local.LOOP_CUT_STREAM),
                             old_repeated_ngram_backend(ids, n, k, w, start))
            det = vllm_local.LoopDetector(n, k, w, ids[:start], vllm_local.LOOP_CUT_STREAM)
            pos = start
            while pos < len(ids):
                step = rng.randint(1, 4)
                det.feed(ids[pos:pos + step])
                pos += step
            self.assertEqual(det.loop, old_repeated_ngram_backend(ids, n, k, w, start))

    def test_stream_kth_is_the_detecting_occurrence(self):
        rng = random.Random(3)
        for _ in range(500):
            ids = [rng.randrange(3) for _ in range(80)]
            loop = vllm_local.repeated_ngram(ids, 3, 3, 30, rng.randint(0, 40), vllm_local.LOOP_CUT_STREAM)
            if loop:
                self.assertEqual(loop["kth_start"], loop["detected_at"] - loop["n"])

    def test_both_backends_keep_their_rule_by_default(self):
        self.assertEqual(tri_backend.repeated_ngram([1, 2] * 4, 2, 4, 20)["kth_start"], 6)
        self.assertIsNone(tri_backend.repeated_ngram([1, 2, 3, 4], 2, 4, 20))
        rng = random.Random(11)
        for _ in range(500):
            ids = [rng.randrange(3) for _ in range(rng.randint(0, 80))]
            start = rng.randint(0, len(ids))
            self.assertEqual(vllm_local.repeated_ngram(ids, 2, 3, 30, start),
                             old_repeated_ngram_vllm_local(ids, 2, 3, 30, start))
            self.assertEqual(tri_backend.repeated_ngram(ids, 2, 3, 30, start),
                             old_repeated_ngram_backend(ids, 2, 3, 30, start))


class EarlyAbortTests(unittest.TestCase):
    def run_v75(self, case, flag, chunk=1, cut=None):
        model, prompt, max_tokens, stop, hist = case
        backend = v75_backend(model, FakeTok(), chunk)
        with env(V75_LOOP_EARLY_ABORT=flag, V75_LOOP_CUT=cut), fake_vllm():
            res = backend._one_stream_loop(prompt, max_tokens, *self.loop, stop=stop, hist=list(hist))
        self.assertFalse(backend.llm.llm_engine.has_unfinished_requests())
        return res, backend

    def run_tri(self, case, flag, chunk=1):
        model, prompt, max_tokens, stop, hist = case
        backend = tri_local_backend(model, FakeTok(), chunk)
        with env(V75_LOOP_EARLY_ABORT=flag), fake_vllm():
            res = backend._one_stream_loop(prompt, max_tokens, *self.loop, stop=stop, hist=list(hist))
        self.assertFalse(backend.llm.llm_engine.has_unfinished_requests())
        return res, backend

    def test_early_abort_equals_post_hoc_and_old_code_for_both_backends(self):
        tok, cuts, saved = FakeTok(), 0, 0
        for self.loop in LOOPS:
            for case in cases():
                model, prompt, max_tokens, stop, hist = case
                ref = full_output(model, tok, prompt, max_tokens, stop)
                old_v75 = old_vllm_local_segment(tok, ref, hist, *self.loop)
                old_tri = old_backend_segment(tok, ref, hist, *self.loop)
                for chunk in (1, 3):
                    with self.subTest(loop=self.loop, prompt=prompt, chunk=chunk):
                        post_v75, slow = self.run_v75(case, "0", chunk)
                        fast_v75, fast = self.run_v75(case, "1", chunk)
                        self.assertEqual(post_v75, old_v75)
                        self.assertEqual(fast_v75, old_v75)
                        post_tri, _ = self.run_tri(case, "0", chunk)
                        fast_tri, _ = self.run_tri(case, "1", chunk)
                        self.assertEqual(post_tri, old_tri)
                        self.assertEqual(fast_tri, old_tri)
                        self.assertEqual(slow.llm.llm_engine.computed, len(ref.token_ids))
                        self.assertLessEqual(fast.llm.llm_engine.computed, len(ref.token_ids))
                        if fast_v75["loop"] is not None:
                            cuts += 1
                            saved += len(ref.token_ids) - fast.llm.llm_engine.computed
                            self.assertLess(fast.llm.llm_engine.computed - (fast_v75["loop"]["detected_at"] - len(hist)),
                                            chunk)
        self.assertGreater(cuts, 50)
        self.assertGreater(saved, 1000)

    def test_stream_rule_matches_leaderboard_streaming_backend(self):
        tok, differs = FakeTok(), 0
        for self.loop in LOOPS:
            for case in cases():
                model, prompt, max_tokens, stop, hist = case
                remote = remote_backend(model, tok)
                lb = remote._one_stream_loop(prompt, max_tokens, *self.loop, stop=stop, hist=list(hist))
                with self.subTest(loop=self.loop, prompt=prompt):
                    for flag in ("0", "1"):
                        v75, fast = self.run_v75(case, flag, cut="stream")
                        self.assertEqual(v75, lb)
                        self.assertEqual(self.run_tri(case, flag)[0], lb)
                    if flag == "1" and lb["loop"] is not None:
                        self.assertEqual(fast.llm.llm_engine.computed, len(remote.session.requests[0].tokens))
                    legacy, _ = self.run_v75(case, "1")
                    differs += legacy != lb
        self.assertGreater(differs, 0)

    def test_crafted_rule_differences(self):
        self.loop = (2, 3, 50)
        inserted, closed = cases()[-2], cases()[-1]
        legacy, _ = self.run_v75(inserted, "1")
        stream, _ = self.run_v75(inserted, "1", cut="stream")
        self.assertLess(legacy["loop"]["kth_start"], stream["loop"]["kth_start"])
        self.assertEqual(stream["loop"]["kth_start"], stream["loop"]["detected_at"] - 2)
        self.assertIsNone(self.run_v75(closed, "1")[0]["loop"])
        self.assertIsNotNone(self.run_v75(closed, "1", cut="stream")[0]["loop"])
        self.assertIsNotNone(self.run_tri(closed, "1")[0]["loop"])


    def test_default_is_the_post_hoc_path(self):
        tok, self.loop = FakeTok(), (2, 3, 20)
        model, prompt, max_tokens, stop, hist = cases()[1]
        ref = full_output(model, tok, prompt, max_tokens, stop)
        for make in (v75_backend, tri_local_backend):
            backend = make(model, tok)
            with env(V75_LOOP_EARLY_ABORT=None), fake_vllm():
                self.assertFalse(vllm_local.early_abort_enabled())
                got = backend._one_stream_loop(prompt, max_tokens, *self.loop, stop=stop, hist=hist)
            self.assertIsNotNone(got["loop"])
            self.assertEqual(backend.llm.llm_engine.computed, len(ref.token_ids))
            self.assertEqual(backend.usage["early_aborts"], 0)


from hau_asr import bridge


class FakePass:
    def __init__(self, name, log, fail=None, barrier=None, delay=0.01):
        self.name, self.log, self.fail, self.barrier, self.delay = name, log, fail, barrier, delay


def asr(log, fail=None, whisper_fail_at=None, barrier=None):
    provider = bridge.HauASR()
    provider.config, provider.root, provider.stats = CONFIG, Path("split"), {}
    provider.plain, provider.hot, provider.main = (
        FakePass(name, log, (fail or {}).get(name), barrier) for name in ("plain", "hot", "main"))
    calls = []


    provider._whisper = whisper
    return provider, calls


@contextmanager
def asr_env(parallel):
    hotwords = sys.modules["hotwords"]
    with patch.dict(os.environ, {"HAU_ASR_PARALLEL": parallel}), \
         patch.object(hotwords, "build_hotwords", side_effect=lambda item, mode, max_n, min_syl: [f"AN {max_n}"]), \
         patch.object(hotwords, "format_hotwords", side_effect=lambda words: "/".join(words) or None), \
         patch.object(bridge, "load_audio", side_effect=lambda path, stats: np.ones(len(str(path)) * 100)):
        yield


def outcome(fn):
    try:
        return "ok", fn()
    except Exception as exc:
        return type(exc).__name__, str(exc)


class ParallelASRTests(unittest.TestCase):

    def test_gip_pass_results_identical(self):
        waves = [np.ones(5), np.ones(9)]
        texts = {}
        for parallel in ("0", "1"):
            provider, _ = asr([])
            with asr_env(parallel):
                texts[parallel] = provider._gip(SAMPLE, waves)
        self.assertEqual(texts["0"], texts["1"])


    def test_flag_values(self):
        for value, want in (("1", True), ("0", False), ("off", False), ("false", False), ("2", True)):
            with patch.dict(os.environ, {"HAU_ASR_PARALLEL": value}):
                self.assertIs(bridge.parallel_enabled(), want)
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(bridge.parallel_enabled())


if __name__ == "__main__":
    unittest.main()
