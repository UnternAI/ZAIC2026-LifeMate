from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path


TARGET_PRESETS = {

    "base128": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],

    "full248": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"],
}
EXPECTED_PAIRS = {"base128": 128, "full248": 248}
FAMILIES = {
    "mlp": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
    "full_attention": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    "linear_attention": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
                         "linear_attn.in_proj_b", "linear_attn.out_proj"),
}


def lora_family(name: str) -> str:
    for fam, keys in FAMILIES.items():
        if any(f".{k}." in name for k in keys):
            return fam
    return "other"


def check_lora_pairs(param_names, preset: str) -> dict:
    """Count LoRA pairs from parameter names; raise if the count or the location is wrong."""
    a = [n for n in param_names if n.endswith("lora_A.default.weight")]
    fams = Counter(lora_family(n) for n in a)
    outside = [n for n in a if "language_model" not in n]
    if outside:
        raise ValueError(f"{len(outside)} LoRA pairs outside the language model, e.g. {outside[0]}")
    want = EXPECTED_PAIRS.get(preset)
    if want is not None and len(a) != want:
        raise ValueError(f"target {preset}: expected {want} LoRA pairs, got {len(a)} {dict(fams)}")
    return {"pairs": len(a), "by_family": dict(fams)}


DEFAULTS = {
    "data": None, "eval_data": None, "model": "unsloth/Qwen3.5-4B", "revision": None,
    "out": "outputs/qwen35-4b-lifemate", "max_len": 16384, "load_4bit": False,
    "grad_ckpt": "unsloth",
    "r": 16, "alpha": 16, "lora_dropout": 0.0, "use_rslora": False, "target": "base128",
    "epochs": 2.0, "max_steps": -1, "lr": 2e-4, "scheduler": "cosine", "warmup_ratio": 0.03,
    "weight_decay": 0.01, "max_grad_norm": 1.0, "optim": "adamw_8bit",
    "batch_size": 1, "grad_accum": 8, "seed": 3407,
    "loss_mode": "token_pool", "action_weight": 1.0, "loss_weights": None, "arg_key_weight": 0.3,
    "max_arg_factor": 3.0, "behaviour_target": None, "source_weights": None,
    "min_row_weight": 0.4, "max_row_weight": 2.0,
    "sampler": "random", "source_share": None, "source_max_share": None, "source_groups": None, "sampler_by_step": True,
    "samples_per_epoch": None, "max_repeat": 2.0, "group_cap": None, "sampler_strict": False,
    "exclude_groups": None, "dev_frac": None, "dev_seed": 3407,
    "eval_every_frac": None, "eval_max_rows": 400, "save_total_limit": 2, "select_by": "last",
    "resume": "no", "no_merge": False, "strict_args": True, "token_cache": None,


    "stop_after_epoch": None, "save_every_frac": None, "init_adapter": None, "force_resume": False,


    "replay_data": None, "replay_share": 0.4, "exclude_ids": None,
}
LIST_OR_DICT = {"behaviour_target", "source_weights", "loss_weights", "source_share", "source_max_share"}
SAMPLERS = ("random", "weighted", "stratified", "replay")
POOLS = ("new", "replay")
LOSS_MODES = ("token_pool", "per_part")

PART_WEIGHTS = {"think": 0.35, "decide": 0.15, "name": 0.15, "args": 0.30, "cont": 0.10, "end": 0.05, "syntax": 0.05,
                "reply": 0.10}


def parse_mapping(text):
    """``call=0.7,stop=0.22`` or a dict from YAML -> {str: float}."""
    if text is None or isinstance(text, dict):
        return None if text is None else {str(k): float(v) for k, v in text.items()}
    out = {}
    for part in str(text).split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def load_config(yaml_path: str | None, cli: dict) -> dict:
    """DEFAULTS <- YAML file <- CLI values that were actually given (not None). Unknown YAML keys are an error."""
    cfg = dict(DEFAULTS)
    if yaml_path:
        import yaml
        doc = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        unknown = sorted(set(doc) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"unknown keys in {yaml_path}: {unknown}")
        cfg.update(doc)
    cfg.update({k: v for k, v in cli.items() if v is not None and k in DEFAULTS})
    for k in LIST_OR_DICT:
        cfg[k] = parse_mapping(cfg[k])
    ev = cfg["eval_every_frac"]
    if ev is not None and str(ev).lower() != "epoch":
        ev = float(ev)
        if not 0 < ev <= 1:
            raise ValueError("eval_every_frac must be in (0, 1] or 'epoch'")
    cfg["eval_every_frac"] = "epoch" if ev is not None and str(ev).lower() == "epoch" else ev
    sel = cfg["select_by"]
    if sel != "last" and not (sel in ("loss", "loss_thinking", "loss_action") or sel.startswith(("part_", "acc_"))):
        raise ValueError("select_by must be last, loss, loss_thinking, loss_action, part_<part> or acc_<decide|name|"
                         f"values|action>, got {sel!r}")
    if cfg["dev_frac"] is not None and not 0 < float(cfg["dev_frac"]) < 0.5:
        raise ValueError("dev_frac must be in (0, 0.5)")
    eg = cfg["exclude_groups"]
    cfg["exclude_groups"] = sorted({x.strip() for x in (eg.split(",") if isinstance(eg, str) else eg or []) if x.strip()})
    if cfg["target"] not in TARGET_PRESETS:
        raise ValueError(f"target must be one of {sorted(TARGET_PRESETS)}")
    if cfg["behaviour_target"]:
        s = sum(cfg["behaviour_target"].values())
        if not math.isclose(s, 1.0, abs_tol=1e-6):
            raise ValueError(f"behaviour_target must sum to 1, got {s}")
    if cfg["resume"] not in ("no", "auto"):
        raise ValueError("resume must be no | auto")
    if cfg["stop_after_epoch"] is not None:
        cfg["stop_after_epoch"] = int(cfg["stop_after_epoch"])
        if cfg["stop_after_epoch"] < 1:
            raise ValueError("stop_after_epoch must be >= 1")
    if cfg["save_every_frac"] is not None:
        cfg["save_every_frac"] = float(cfg["save_every_frac"])
        if not 0 < cfg["save_every_frac"] <= 1:
            raise ValueError("save_every_frac must be in (0, 1] (a fraction of one epoch)")
        if cfg["select_by"] != "last":
            raise ValueError("save_every_frac needs select_by last (best-checkpoint selection saves on the eval steps)")
    cfg["force_resume"] = str(cfg["force_resume"]).lower() in ("1", "true", "yes", "on")
    if cfg["sampler"] not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}")
    if cfg["replay_data"] and cfg["sampler"] == "random":
        cfg["sampler"] = "replay"
    if (cfg["sampler"] == "replay") != bool(cfg["replay_data"]):
        raise ValueError("sampler replay and replay_data go together (data = new rows, replay_data = old rows); "
                         "replay_data cannot be combined with the weighted / stratified samplers")
    cfg["replay_share"] = float(cfg["replay_share"])
    if not 0 < cfg["replay_share"] < 1:
        raise ValueError("replay_share must be in (0, 1)")
    ex = cfg["exclude_ids"]
    cfg["exclude_ids"] = [x.strip() for x in (ex.split(",") if isinstance(ex, str) else ex or []) if str(x).strip()]
    if cfg["sampler"] == "weighted" and not (cfg["behaviour_target"] or cfg["source_weights"]):
        raise ValueError("sampler weighted needs behaviour_target or source_weights")
    if cfg["sampler"] != "stratified" and (cfg["source_share"] or cfg["source_max_share"]):
        raise ValueError("source_share / source_max_share need sampler: stratified")
    if cfg["loss_mode"] not in LOSS_MODES:
        raise ValueError(f"loss_mode must be one of {LOSS_MODES}")
    unknown = sorted(set(cfg["loss_weights"] or {}) - set(PART_WEIGHTS))
    if unknown:
        raise ValueError(f"unknown loss_weights {unknown}; parts are {sorted(PART_WEIGHTS)}")
    cfg["loss_weights"] = {**PART_WEIGHTS, **(cfg["loss_weights"] or {})}
    if cfg["loss_weights"]["think"] <= 0:
        raise ValueError("loss_weights.think must be > 0: a zero thinking loss lets the model drift back to its native "
                         "thinking style")
    return cfg


BEHAVIOURS = ("call", "stop", "ask", "no_call")
_USER = re.compile(r"<\|im_start\|>user\n(?!<tool_response>)")
_DONE_ASSISTANT = re.compile(r"<\|im_start\|>assistant\n.*?<\|im_end\|>", re.S)


def infer_behaviour(segments) -> str:

    prompt = "".join(t for t, f in segments if not f)
    comp = "".join(t for t, f in segments if f)
    action = comp.split("</think>", 1)[1] if "</think>" in comp else comp
    if "sys.ask_missing_info" in action:
        return "ask"
    if "<tool_call>" in action:
        return "call"
    starts = [m.start() for m in _USER.finditer(prompt)]
    tail = prompt[starts[-1]:] if starts else prompt
    return "stop" if "<tool_call>" in tail else "no_call"


def infer_step(segments) -> int:
    """How many assistant actions of the current user turn come before this step (0 = first step of the turn).
    Counts the finished assistant turns after the last real user turn; the open turn being generated does not count."""
    prompt = "".join(t for t, f in segments if not f)
    starts = [m.start() for m in _USER.finditer(prompt)]
    tail = prompt[starts[-1]:] if starts else prompt
    return len(_DONE_ASSISTANT.findall(tail))


K_PROMPT, K_THINK, K_DECIDE, K_NAME, K_KEY, K_VALUE, K_CONT, K_SYNTAX, K_REPLY, K_END = range(10)
KIND_NAMES = {K_THINK: "think", K_DECIDE: "decide", K_NAME: "name", K_KEY: "key", K_VALUE: "value", K_CONT: "cont",
              K_SYNTAX: "syntax", K_REPLY: "reply", K_END: "end"}

_PRIORITY = {K_DECIDE: 9, K_NAME: 8, K_VALUE: 7, K_KEY: 6, K_CONT: 5, K_END: 4, K_REPLY: 3, K_THINK: 2, K_SYNTAX: 1,
             K_PROMPT: 0}
FORMAT_VERSION = 5
THINK_END, IM_END, TOOL_OPEN, FUNC_CLOSE = "</think>", "<|im_end|>", "<tool_call>", "</function>"
_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _segments(row):
    return row["segments"] if "segments" in row else [[row["prompt"], 0], [row["completion"], 1]]


def tag_chars(text: str, arg_base: int = 0):

    n = len(text)
    kinds, args = [K_SYNTAX] * n, [0] * n

    def mark(lo, hi, kind, arg=0):
        for i in range(lo, hi):
            kinds[i], args[i] = kind, arg
    start = 0
    e = text.find(THINK_END)
    if e >= 0:
        start = e + len(THINK_END)
        mark(0, start, K_THINK)
    end = text.rfind(IM_END)
    end = end if end >= start and not text[end + len(IM_END):].strip() else n
    mark(end, min(n, end + len(IM_END)), K_END)
    i = start
    while i < end and text[i].isspace():
        i += 1
    if i >= end:
        return kinds, args, 0, True
    if not text.startswith(TOOL_OPEN, i):
        mark(i, i + 1, K_DECIDE)
        mark(i + 1, end, K_REPLY)
        return kinds, args, 0, True
    n_args, first, last = arg_base, True, i
    for m in _CALL.finditer(text, i, end):
        mark(m.start(), m.start() + len(TOOL_OPEN), K_DECIDE if first else K_CONT)
        mark(*m.span(1), K_NAME)
        for q in _PARAM.finditer(text, *m.span(2)):
            n_args += 1
            mark(q.start(), q.start(1), K_CONT, n_args)
            mark(*q.span(1), K_KEY, n_args)
            mark(*q.span(2), K_VALUE, n_args)
        mark(m.end(2), m.end(2) + len(FUNC_CLOSE), K_CONT)
        first, last = False, m.end()
    if first:
        mark(i, i + len(TOOL_OPEN), K_DECIDE)
        mark(i + len(TOOL_OPEN), end, K_VALUE)
        return kinds, args, 0, False
    return kinds, args, n_args - arg_base, not text[last:end].strip()


def tag_tokens(text: str, offsets, has_loss, arg_base: int = 0):
    """Kind and argument index per token of one segment, from the tokenizer's character offsets."""
    if not has_loss:
        return [K_PROMPT] * len(offsets), [0] * len(offsets), 0, True
    ck, ca, n_args, parsed = tag_chars(text, arg_base)
    kinds, args = [], []
    for lo, hi in offsets:
        best = max(range(lo, hi), key=lambda i: _PRIORITY[ck[i]], default=None)
        kinds.append(K_SYNTAX if best is None else ck[best])
        args.append(0 if best is None else ca[best])


    start = next((i for i, k in enumerate(ck) if k == K_DECIDE), None)
    rest = K_SYNTAX if start is not None and text.startswith(TOOL_OPEN, start) else K_REPLY
    seen = False
    for i, k in enumerate(kinds):
        if k == K_DECIDE:
            if seen:
                kinds[i] = rest
            seen = True
    return kinds, args, n_args, parsed


def tag_row(segs, toks):
    """``toks`` = (ids, offsets) per segment -> flat ids, kinds, args and (n_args, parsed) of the row."""
    ids, kinds, args, n_args, parsed = [], [], [], 0, True
    for (text, has_loss), (t, off) in zip(segs, toks):
        k, a, n, ok = tag_tokens(text, off, has_loss, n_args)
        ids += list(t); kinds += k; args += a
        n_args += n; parsed = parsed and ok
    return ids, kinds, args, n_args, parsed


def encode_row(row: dict, tokenize) -> dict:
    """One row with ``tokenize(text) -> (ids, offsets)``; same result as the batched store (tests and checks)."""
    segs = _segments(row)
    ids, kinds, args, n_args, parsed = tag_row(segs, [tokenize(t) for t, _ in segs])
    return {"input_ids": ids, "kinds": kinds, "args": [min(a, 127) for a in args], "n_args": n_args, "parsed": parsed}


class RowStore:
    """Rows as flat arrays (int32 ids, int8 kinds, int8 argument index, int64 offsets) plus per-row metadata: about
    6 bytes per token instead of about 58 for Python lists, and DataLoader workers share it without copying."""

    def __init__(self, ids, kinds, args, offsets, meta):
        import numpy as np
        self.ids = np.asarray(ids, dtype=np.int32)
        self.kinds = np.asarray(kinds, dtype=np.int8)
        self.args = np.asarray(args, dtype=np.int8)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.meta = list(meta)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        item = {"input_ids": self.ids[a:b], "kinds": self.kinds[a:b], "args": self.args[a:b]}
        pool = self.meta[i].get("pool")
        if pool is not None:
            item["pool"] = POOLS.index(pool)
        return item

    @classmethod
    def concat(cls, stores, pools=None):
        """One store holding the rows of ``stores`` in order; ``pools`` names the pool of each store's rows."""
        import numpy as np
        ids = np.concatenate([s.ids for s in stores])
        offs, base, meta = [np.zeros(1, dtype=np.int64)], 0, []
        for j, s in enumerate(stores):
            offs.append(np.asarray(s.offsets[1:], dtype=np.int64) + base)
            base += int(s.offsets[-1])
            meta += [{**m, "pool": pools[j]} if pools else dict(m) for m in s.meta]
        return cls(ids, np.concatenate([s.kinds for s in stores]), np.concatenate([s.args for s in stores]),
                   np.concatenate(offs), meta)

    def subset(self, idx):
        import numpy as np
        idx = list(idx)
        cut = lambda arr: [arr[self.offsets[i]:self.offsets[i + 1]] for i in idx]
        cat = lambda xs: np.concatenate(xs) if xs else []
        ids = cut(self.ids)
        return RowStore(cat(ids), cat(cut(self.kinds)), cat(cut(self.args)),
                        np.concatenate([[0], np.cumsum([len(x) for x in ids])]), [self.meta[i] for i in idx])

    def token_counts(self) -> dict:
        import numpy as np
        out = {"input": int(len(self.ids))}
        out.update({name: int(np.sum(self.kinds == k)) for k, name in KIND_NAMES.items()})
        out["thinking"] = out["think"]
        out["action"] = int(np.sum(self.kinds > K_THINK))
        return out

    def mean_args(self) -> float:
        """Mean number of arguments over the rows that call a tool with at least one argument (>= 1)."""
        n = [m["n_args"] for m in self.meta if m.get("n_args")]
        return max(1.0, sum(n) / len(n)) if n else 1.0

    def save(self, stem):
        import numpy as np
        np.savez(str(stem) + ".npz", ids=self.ids, kinds=self.kinds, args=self.args, offsets=self.offsets)
        Path(str(stem) + ".meta.json").write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, stem):
        import numpy as np
        z = np.load(str(stem) + ".npz")
        meta = json.loads(Path(str(stem) + ".meta.json").read_text(encoding="utf-8"))
        return cls(z["ids"], z["kinds"], z["args"], z["offsets"], meta)


def build_store(path, tokenize_batch, max_len: int, cache_dir=None, cache_key: str = "", log=print,
                chunk: int = 256) -> RowStore:

    import numpy as np
    stem = None
    if cache_dir:
        key = hashlib.sha256(f"{file_sha256(path)}|{cache_key}|{max_len}|{FORMAT_VERSION}".encode()).hexdigest()
        stem = Path(cache_dir) / f"{Path(path).stem}_{key[:16]}"
        if Path(str(stem) + ".npz").is_file() and Path(str(stem) + ".meta.json").is_file():
            store = RowStore.load(stem)
            log(f"[data] {path}: {len(store)} rows from cache {stem}.npz")
            return store
    ids, kinds, args, lens, meta = [], [], [], [], []
    count = Counter()

    def flush(batch):
        texts = [t for r in batch for t, _ in _segments(r)]
        toks, k = tokenize_batch(texts), 0
        for r in batch:
            segs = _segments(r)
            row_ids, row_kinds, row_args, n_args, parsed = tag_row(segs, toks[k:k + len(segs)])
            k += len(segs)
            if len(row_ids) > max_len:
                count["skipped"] += 1
                continue
            beh = r.get("behaviour")
            if beh is None:
                beh = infer_behaviour(segs)
                count["inferred"] += 1
            if beh not in BEHAVIOURS:
                raise ValueError(f"row {r.get('id')}: behaviour {beh!r} not in {BEHAVIOURS}")
            count["unparsed"] += not parsed
            ids.append(np.asarray(row_ids, dtype=np.int32))
            kinds.append(np.asarray(row_kinds, dtype=np.int8))
            args.append(np.asarray([min(a, 127) for a in row_args], dtype=np.int8))
            lens.append(len(row_ids))
            step = int(r["step"]) if r.get("step") is not None else infer_step(segs)
            meta.append({"id": r.get("id"), "key": r.get("key"), "source": r.get("source", "unknown"),
                         "behaviour": beh, "n_args": n_args, "parsed": parsed, "step": step,
                         "group": r.get("group"),
                         "repeat_key": r.get("repeat_key") or f"{r.get('id')}#{step}"})

    batch = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                batch.append(json.loads(line))
                if len(batch) == chunk:
                    flush(batch)
                    batch = []
    if batch:
        flush(batch)
    cat = lambda xs: np.concatenate(xs) if xs else []
    store = RowStore(cat(ids), cat(kinds), cat(args), np.concatenate([[0], np.cumsum(lens)]), meta)
    log(f"[data] {path}: {len(store)} rows, {count['skipped']} longer than {max_len} tokens skipped, behaviour inferred "
        f"for {count['inferred']}, tool calls not in the expected format: {count['unparsed']}")
    if stem is not None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        store.save(stem)
        log(f"[data] cached -> {stem}.npz")
    return store


FINGERPRINT_HARD = ("data_sha256", "eval_sha256", "rows", "rows_per_update", "epochs", "max_steps", "lr", "scheduler",
                    "warmup_ratio", "optim", "weight_decay", "seed", "r", "alpha", "target", "loss_mode", "loss_weights",
                    "sampler", "source_share", "source_max_share", "samples_per_epoch", "behaviour_target",
                    "source_weights", "exclude_groups", "dev_frac", "dev_seed", "init_adapter_sha256", "model", "revision",
                    "max_len", "action_weight", "arg_key_weight", "max_arg_factor", "min_row_weight",
                    "max_row_weight", "max_repeat", "group_cap", "source_groups", "sampler_by_step",
                    "sampler_strict", "lora_dropout", "use_rslora", "load_4bit", "max_grad_norm", "strict_args",
                    "weighted_draw_version",

                    "replay_share", "replay_sha256", "exclude_ids_sha256", "rows_new", "rows_replay")
FINGERPRINT_SOFT = ("world", "grad_accum", "batch_size", "eval_every_frac", "save_every_frac", "save_total_limit",
                    "stop_after_epoch", "eval_max_rows", "select_by", "grad_ckpt")


def run_fingerprint(cfg: dict, *, world: int, rows: int, data_sha: str, eval_sha, init_sha, extra=None) -> dict:

    fp = {k: cfg.get(k) for k in FINGERPRINT_HARD + FINGERPRINT_SOFT if k in cfg}
    fp.update(world=world, rows=rows, rows_per_update=cfg["batch_size"] * cfg["grad_accum"] * world,
              data_sha256=data_sha, eval_sha256=eval_sha, init_adapter_sha256=init_sha, **(extra or {}))
    if cfg.get("sampler") == "weighted":


        fp["weighted_draw_version"] = "seed-plus-epoch-v1"
    return json.loads(json.dumps(fp, default=str))


def fingerprint_mismatch(saved: dict, now: dict):
    """(hard, soft): {key: (saved, now)} for keys that differ. Hard = the resumed run would not continue the same run."""
    diff = lambda keys: {k: (saved.get(k), now.get(k)) for k in keys if saved.get(k) != now.get(k)}
    return diff(FINGERPRINT_HARD), diff(FINGERPRINT_SOFT)


CKPT_FILES = ("trainer_state.json", "optimizer.pt", "scheduler.pt")


def last_complete_checkpoint(ckpt_dir):
    """Newest checkpoint-N that was fully written (Trainer writes trainer_state.json after the model, optimizer and
    scheduler). A run killed while saving (credit or time limit) leaves an incomplete folder: it is skipped."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return None
    cands = sorted((int(m.group(1)), p) for p in ckpt_dir.iterdir()
                   if p.is_dir() and (m := re.fullmatch(r"checkpoint-(\d+)", p.name)))
    for _, p in reversed(cands):
        has_model = any((p / f).is_file() for f in ("adapter_model.safetensors", "adapter_model.bin",
                                                     "model.safetensors", "pytorch_model.bin"))
        if has_model and all((p / f).is_file() for f in CKPT_FILES):
            return str(p)
    return None


def adapter_sha256(adapter_dir) -> str:
    d = Path(adapter_dir)
    f = d / "adapter_model.safetensors"
    return file_sha256(f if f.is_file() else d / "adapter_model.bin")


def load_init_adapter(model, adapter_dir, target_modules, r: int, alpha: int, log=print) -> dict:
    """Warm start: copy LoRA weights of a saved adapter (e.g. checkpoint-4140) into the freshly built PEFT model. The
    adapter must have the same rank, alpha and target modules. Optimizer and schedule start new. Returns a report."""
    from peft import set_peft_model_state_dict
    d = Path(adapter_dir)
    ac = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    saved_t = ac.get("target_modules") or []
    if isinstance(saved_t, str):
        log(f"[init] adapter target_modules is a regex ({saved_t[:80]}...): layers checked through the weight names")
        bad_targets = False
    else:
        bad_targets = set(saved_t) != set(target_modules)
    if ac.get("r") != r or ac.get("lora_alpha") != alpha or bad_targets:
        raise ValueError(f"init adapter {d} has r {ac.get('r')} alpha {ac.get('lora_alpha')} targets {saved_t}; "
                         f"this run builds r {r} alpha {alpha} targets {sorted(target_modules)}")
    if (d / "adapter_model.safetensors").is_file():
        from safetensors.torch import load_file
        sd = load_file(str(d / "adapter_model.safetensors"))
    else:
        import torch
        sd = torch.load(str(d / "adapter_model.bin"), map_location="cpu")
    n_model = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
    res = set_peft_model_state_dict(model, sd)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    missing = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
    if len(sd) != n_model:
        missing = missing or [f"adapter has {len(sd)} LoRA tensors, this model {n_model}"]
    if unexpected or missing:
        raise ValueError(f"init adapter {d}: {len(unexpected)} unexpected keys (e.g. {unexpected[:2]}), "
                         f"{len(missing)} LoRA weights not loaded (e.g. {missing[:2]})")
    moved = sum(int(p.detach().abs().sum().item() > 0) for n, p in model.named_parameters() if "lora_B" in n)
    rep = {"adapter": str(d), "tensors": len(sd), "lora_B_nonzero": moved, "sha256": adapter_sha256(d)}
    log(f"[init] LoRA warm start from {d}: {len(sd)} tensors, {moved} lora_B matrices non-zero")
    if moved == 0:
        raise ValueError(f"init adapter {d}: every lora_B is zero (an untrained adapter?)")
    return rep


SESSION = re.compile(r"^((?:train|public|holdout)_\d+)")


def lineage(row) -> set:
    out = {str(row.get("id"))}
    for v in (row.get("id"), row.get("key"), row.get("source_id"), row.get("session")):
        m = SESSION.match(str(v or ""))
        if m:
            out.add(m.group(1))
    return out


def read_ids(path) -> set:

    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if not t or t.startswith("#"):
                continue
            if t.startswith("{"):
                ids |= lineage(json.loads(t))
            else:
                ids.add(t)
    return ids


def drop_lineage(store, banned: set, what: str, log=print):

    keep = [i for i, m in enumerate(store.meta) if not lineage(m) & banned]
    if len(keep) < len(store):
        gone = sorted({str(m.get("id")) for m in store.meta if lineage(m) & banned})
        log(f"[data] {what}: dropped {len(store) - len(keep)} rows of {len(gone)} excluded sessions (e.g. {gone[:4]})")
        if not keep:
            raise SystemExit(f"{what}: every row belongs to an excluded session")
        return store.subset(keep)
    return store


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_greater_is_better(select_by: str) -> bool:

    return select_by.startswith("acc_")


def split_dev_sessions(meta, frac: float, seed: int = 3407):

    import hashlib
    by_id = {}
    for i, m in enumerate(meta):
        by_id.setdefault(str(m.get("id")), []).append(i)
    order = sorted(by_id, key=lambda s: hashlib.sha256(f"{seed}|{s}".encode()).hexdigest())
    want, dev_ids, n = frac * len(meta), [], 0
    for s in order:
        if n >= want:
            break
        dev_ids.append(s)
        n += len(by_id[s])
    dev = sorted(i for s in dev_ids for i in by_id[s])
    held = set(dev)
    return [i for i in range(len(meta)) if i not in held], dev, sorted(dev_ids)


def row_weights(rows, behaviour_target=None, source_weights=None, lo=0.4, hi=2.0):

    rows = rows.meta if isinstance(rows, RowStore) else rows
    n = len(rows)
    share = Counter(r["behaviour"] for r in rows)
    out = []
    for r in rows:
        x = 1.0
        if behaviour_target:
            if r["behaviour"] not in behaviour_target:
                raise ValueError(f"behaviour {r['behaviour']} has no target share")
            x = behaviour_target[r["behaviour"]] / (share[r["behaviour"]] / n)
        x *= (source_weights or {}).get(r["source"], 1.0)
        out.append(min(hi, max(lo, x)))
    tot = sum(out)
    mix = Counter()
    for r, x in zip(rows, out):
        mix[r["behaviour"]] += x / tot
    report = {"observed": {b: round(share[b] / n, 4) for b in sorted(share)},
              "expected_after_sampling": {b: round(v, 4) for b, v in sorted(mix.items())},
              "clipped_rows": sum(1 for r, x in zip(rows, out) if x in (lo, hi))}
    return out, report


class Collator:
    """Pads a batch on the right. Items hold ``input_ids``, ``kinds`` and ``args`` (RowStore items or ``encode_row``)."""

    def __init__(self, pad_id: int, action_weight: float = 1.0):
        self.pad_id, self.action_weight = pad_id, action_weight

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)

        def pad(key, value):
            return torch.tensor([[int(x) for x in b[key]] + [value] * (n - len(b[key])) for b in batch])
        ids, kinds = pad("input_ids", self.pad_id), pad("kinds", K_PROMPT)
        w = torch.where(kinds == K_THINK, 1.0, float(self.action_weight)) * (kinds != K_PROMPT)
        out = {"input_ids": ids, "labels": torch.where(kinds != K_PROMPT, ids, -100),
               "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
               "loss_weights": w.float(), "kinds": kinds, "arg_ids": pad("args", 0)}
        if all("pool" in b for b in batch):
            out["pool"] = torch.tensor([int(b["pool"]) for b in batch])
        return out


def token_nll(logits, labels, chunk: int = 2048, with_hits: bool = False):
    """Per-position next-token NLL (float32), shape labels[:, 1:]. Logits are upcast chunk by chunk to bound memory.
    ``with_hits`` also returns whether the argmax equals the label."""
    import torch
    import torch.nn.functional as F
    tgt = labels[:, 1:]
    out = torch.zeros(tgt.shape, dtype=torch.float32, device=logits.device)
    hits = torch.zeros(tgt.shape, dtype=torch.bool, device=logits.device) if with_hits else None
    for s in range(0, tgt.size(1), chunk):
        e = min(tgt.size(1), s + chunk)
        lg = logits[:, s:e].float()
        out[:, s:e] = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt[:, s:e].reshape(-1),
                                      ignore_index=-100, reduction="none").view(tgt.size(0), e - s)
        if with_hits:
            hits[:, s:e] = lg.argmax(-1) == tgt[:, s:e]
    return (out, hits) if with_hits else out


def weighted_loss(logits, labels, weights, num_items_in_batch=None):

    nll = token_nll(logits, labels)
    w = weights[:, 1:].to(nll.dtype) * (labels[:, 1:] != -100)
    denom = num_items_in_batch if num_items_in_batch is not None else (labels[:, 1:] != -100).sum()
    if hasattr(denom, "to"):
        denom = denom.to(nll.device)
    return (nll * w).sum() / denom


_SIMPLE_PARTS = (("think", K_THINK), ("decide", K_DECIDE), ("name", K_NAME), ("cont", K_CONT), ("end", K_END),
                 ("syntax", K_SYNTAX), ("reply", K_REPLY))


def row_parts(nll, kinds, args, mean_args: float, key_weight: float = 0.3, max_arg_factor: float = 3.0) -> dict:

    import torch
    out = {}
    for name, code in _SIMPLE_PARTS:
        m = kinds == code
        if m.any():
            out[name] = nll[m].mean()
    n = int(args.max()) if args.numel() else 0
    if n > 0:
        idx = args.long()

        def per_arg(code):
            m = (kinds == code).to(nll.dtype)
            tot = torch.zeros(n + 1, dtype=nll.dtype, device=nll.device).index_add_(0, idx, nll * m)
            cnt = torch.zeros(n + 1, dtype=nll.dtype, device=nll.device).index_add_(0, idx, m)
            return (tot / cnt.clamp_min(1.0))[1:]
        each = key_weight * per_arg(K_KEY) + (1.0 - key_weight) * per_arg(K_VALUE)
        out["args"] = each.sum() * min(1.0, max_arg_factor * mean_args / n) / mean_args
    return out


def per_part_loss(nll, kinds, args, weights: dict, mean_args: float, key_weight: float = 0.3,
                  max_arg_factor: float = 3.0, row_losses: list | None = None):
    """per_part: mean over rows of sum_p weights[p] x part_p. Returns (loss, {part: (sum over rows, rows having it)}).
    ``row_losses`` (a list) receives the loss of every row, in order."""
    total, stats = nll.new_zeros(()), {}
    for b in range(nll.size(0)):
        row = nll.new_zeros(())
        for name, v in row_parts(nll[b], kinds[b], args[b], mean_args, key_weight, max_arg_factor).items():
            row = row + weights[name] * v
            s0, n0 = stats.get(name, (0.0, 0))
            stats[name] = (s0 + float(v.detach()), n0 + 1)
        total = total + row
        if row_losses is not None:
            row_losses.append(float(row.detach()))
    return total / nll.size(0), stats


def _epoch_weighted_cls():
    from torch.utils.data import WeightedRandomSampler

    class EpochWeightedSampler(WeightedRandomSampler):
        """WeightedRandomSampler whose draws are a function of (seed, epoch) only, not of how many epochs this process
        already ran. Without it a resumed run restarts the generator and repeats the draws of epoch 0."""
        def __init__(self, weights, num_samples, seed):
            import torch
            super().__init__(weights, num_samples=num_samples, replacement=True, generator=torch.Generator())
            self.seed, self.epoch = int(seed), 0

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def __iter__(self):
            self.generator.manual_seed(self.seed + self.epoch)
            return super().__iter__()
    return EpochWeightedSampler


def EpochWeightedSampler(weights, num_samples, seed):
    return _epoch_weighted_cls()(weights, num_samples, seed)


def make_trainer_class(base):
    """``base`` is transformers.Trainer. Adds the two loss modes, a weighted row sampler and an evaluation that reports
    the loss per part and the exact-match rate of the decision, the tool name and the argument values."""
    import torch

    class SFTTrainer(base):
        row_w = None
        epoch_sampler = None
        loss_mode = "token_pool"
        part_weights = dict(PART_WEIGHTS)
        mean_args, key_weight, max_arg_factor = 1.0, 0.3, 3.0

        def configure_loss(self, mode, part_weights=None, mean_args=1.0, key_weight=0.3, max_arg_factor=3.0):
            self.loss_mode, self.mean_args = mode, float(mean_args)
            self.part_weights = {**PART_WEIGHTS, **(part_weights or {})}
            self.key_weight, self.max_arg_factor = key_weight, max_arg_factor


            self.model_accepts_loss_kwargs = mode == "token_pool"
            self._parts, self._pools = {}, {}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            w, kinds, args = inputs.pop("loss_weights"), inputs.pop("kinds"), inputs.pop("arg_ids")
            labels, pool = inputs.pop("labels"), inputs.pop("pool", None)
            out = model(**inputs)
            if self.loss_mode == "per_part":
                nll = token_nll(out.logits, labels)
                rows = [] if (pool is not None and model.training) else None
                loss, stats = per_part_loss(nll, kinds[:, 1:], args[:, 1:], self.part_weights, self.mean_args,
                                            self.key_weight, self.max_arg_factor, row_losses=rows)
                if model.training:
                    for k, (s, n) in stats.items():
                        s0, n0 = self._parts.get(k, (0.0, 0))
                        self._parts[k] = (s0 + s, n0 + n)
                    for p, v in zip(pool.tolist() if rows is not None else [], rows or []):
                        s0, n0 = self._pools.get(POOLS[p], (0.0, 0))
                        self._pools[POOLS[p]] = (s0 + v, n0 + 1)
            else:
                loss = weighted_loss(out.logits, labels, w, num_items_in_batch)
                if (num_items_in_batch is not None and getattr(self.args, "average_tokens_across_devices", False)
                        and self.accelerator.num_processes > 1):
                    loss = loss * self.accelerator.num_processes
            return (loss, out) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            parts, pools = getattr(self, "_parts", None), getattr(self, "_pools", None)
            if parts and "loss" in logs:
                logs = {**logs, **{f"part_{k}": round(s / max(1, n), 4) for k, (s, n) in parts.items()}}
                self._parts = {}
            if pools and "loss" in logs:
                logs = {**logs, **{f"loss_{k}": round(s / max(1, n), 4) for k, (s, n) in pools.items()}}
                self._pools = {}
            return super().log(logs, *args, **kwargs)

        def _get_train_sampler(self, *args, **kwargs):
            if self.epoch_sampler is not None:
                return self.epoch_sampler
            if self.row_w is None:
                return super()._get_train_sampler(*args, **kwargs)


            return EpochWeightedSampler(self.row_w, len(self.train_dataset), self.args.seed)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            sets = self.eval_dataset if eval_dataset is None else eval_dataset
            if isinstance(sets, dict):
                out = {}
                for name, ds in sets.items():
                    out.update(self.evaluate(eval_dataset=name if eval_dataset is None else ds, ignore_keys=ignore_keys,
                                             metric_key_prefix=f"{metric_key_prefix}_{name}"))
                return out
            dl = self.get_eval_dataloader(eval_dataset)
            model = self.model
            was_training = model.training
            model.eval()
            names = [n for n, _ in _SIMPLE_PARTS] + ["args"]
            acc = ("decide", "name", "values", "action")

            sums = torch.zeros(4 + 2 * len(names) + 2 * len(acc), dtype=torch.float64, device=self.args.device)
            with torch.no_grad():
                for batch in dl:
                    batch = self._prepare_inputs(batch)
                    labels, kinds, args = batch.pop("labels"), batch.pop("kinds")[:, 1:], batch.pop("arg_ids")[:, 1:]
                    batch.pop("loss_weights", None); batch.pop("pool", None)
                    nll, hits = token_nll(model(**batch).logits, labels, with_hits=True)
                    t, a = kinds == K_THINK, kinds > K_THINK
                    sums[:4] += torch.stack([(nll * t).sum(), t.sum(), (nll * a).sum(), a.sum()]).double()
                    for b in range(nll.size(0)):
                        parts = row_parts(nll[b], kinds[b], args[b], self.mean_args, self.key_weight, self.max_arg_factor)
                        for i, n in enumerate(names):
                            if n in parts:
                                sums[4 + 2 * i] += parts[n].double(); sums[5 + 2 * i] += 1
                        masks = (kinds[b] == K_DECIDE, kinds[b] == K_NAME, kinds[b] == K_VALUE, a[b])
                        for i, m in enumerate(masks):
                            if m.any():
                                j = 4 + 2 * len(names) + 2 * i
                                sums[j] += hits[b][m].all().double(); sums[j + 1] += 1
            sums = self.accelerator.reduce(sums, reduction="sum").tolist()
            th, nt, ac, na = sums[:4]
            pre = metric_key_prefix
            metrics = {f"{pre}_loss": (th + ac) / max(1.0, nt + na), f"{pre}_loss_thinking": th / max(1.0, nt),
                       f"{pre}_loss_action": ac / max(1.0, na)}
            for i, n in enumerate(names):
                if sums[5 + 2 * i]:
                    metrics[f"{pre}_part_{n}"] = sums[4 + 2 * i] / sums[5 + 2 * i]
            for i, n in enumerate(acc):
                j = 4 + 2 * len(names) + 2 * i
                if sums[j + 1]:
                    metrics[f"{pre}_acc_{n}"] = sums[j] / sums[j + 1]
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            if was_training:
                model.train()
            return metrics

    return SFTTrainer


def make_callbacks(base_cls, out_dir: Path, is_main, log=print, stop_after_epoch=None, fingerprint=None,
                   epoch_adapters=False):
    """``base_cls`` is transformers.TrainerCallback. Line-by-line log file, a check that every LoRA family trains (non-zero
    lora_B gradient at the first optimizer step, lora_B moved at the first step with lr > 0), and a copy of the adapter at the last step (``lora_last``)."""
    out_dir = Path(out_dir)

    class LineLog(base_cls):
        def on_log(self, args, state, control, logs=None, **kw):
            if is_main() and logs:
                with open(out_dir / "train.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    class LoraUpdated(base_cls):

        grad_done = weight_done = False

        @staticmethod
        def _families(model, value):
            hit, total = Counter(), Counter()
            for n, p in model.named_parameters():
                if n.endswith("lora_B.default.weight"):
                    fam = lora_family(n)
                    total[fam] += 1
                    hit[fam] += int(value(p))
            return hit, total

        def _check(self, what, hit, total, step):
            report = {f: f"{hit[f]}/{total[f]}" for f in total}
            log(f"[lora] {what} at optimizer step {step}: {report}")
            dead = [f for f in total if hit[f] == 0]
            if dead:
                raise RuntimeError(f"LoRA families with no {what}: {dead} ({report})")

        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            if self.grad_done or model is None:
                return
            self.grad_done = True
            hit, total = self._families(model, lambda p: p.grad is not None and p.grad.detach().abs().sum().item() > 0)
            self._check("non-zero lora_B gradient", hit, total, state.global_step + 1)

        def on_optimizer_step(self, args, state, control, model=None, optimizer=None, **kw):
            if self.weight_done or model is None or optimizer is None:
                return
            lr = max(float(g.get("lr", 0.0)) for g in optimizer.param_groups)
            if lr <= 0:
                return
            self.weight_done = True
            hit, total = self._families(model, lambda p: p.detach().abs().sum().item() > 0)
            self._check(f"lora_B update (lr {lr:.3g})", hit, total, state.global_step + 1)


        step_lr = 0.0

        def on_step_begin(self, args, state, control, optimizer=None, **kw):
            if optimizer is not None:
                self.step_lr = max(float(g.get("lr", 0.0)) for g in optimizer.param_groups)

        def on_step_end(self, args, state, control, model=None, **kw):
            if model is None or self.weight_done:
                return
            if not self.grad_done:
                self.grad_done = True
                log("[lora] gradient check skipped: on_pre_optimizer_step was not called by this training loop")
            if self.step_lr > 0:
                self.weight_done = True
                hit, total = self._families(model, lambda p: p.detach().abs().sum().item() > 0)
                self._check(f"lora_B update (lr {self.step_lr:.3g}, at step end)", hit, total, state.global_step)

    class SaveLast(base_cls):
        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step == state.max_steps and model is not None and is_main():
                model.save_pretrained(str(out_dir / "lora_last"))

    class StopAfterEpoch(base_cls):
        """Stop at the end of epoch N WITHOUT changing the schedule (unlike max_steps): the checkpoint saved there resumes
        epoch N+1 of the same cosine. Used to split a run across budgets or accounts. Only a run that STARTS before
        epoch N stops there: rerunning the same command (flag still set) on the saved checkpoint continues to the end."""
        start = 0.0

        def on_train_begin(self, args, state, control, **kw):
            self.start = float(state.epoch or 0.0)

        def on_epoch_end(self, args, state, control, **kw):
            if stop_after_epoch and state.epoch is not None and self.start < stop_after_epoch - 1e-6 \
                    and state.epoch >= stop_after_epoch - 1e-6 and state.global_step < state.max_steps:
                control.should_save = True
                control.should_training_stop = True
                log(f"[stop] end of epoch {stop_after_epoch} (step {state.global_step}/{state.max_steps}): saving and "
                    f"stopping; rerun with the same output folder to continue")

    class CheckpointNotes(base_cls):

        def on_save(self, args, state, control, **kw):
            if not is_main():
                return
            ck = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if fingerprint is not None and ck.is_dir():
                (ck / "run_fingerprint.json").write_text(json.dumps(fingerprint, indent=1), encoding="utf-8")
            log(f"[ckpt] saved {ck} (epoch {state.epoch:.2f})")

    class EpochAdapter(base_cls):

        def on_epoch_end(self, args, state, control, model=None, **kw):
            if epoch_adapters and model is not None and is_main() and state.epoch is not None:
                d = out_dir / "epochs" / f"epoch-{round(state.epoch)}"
                model.save_pretrained(str(d))
                log(f"[ckpt] epoch adapter {d} (step {state.global_step})")

    return [LineLog(), LoraUpdated(), SaveLast(), StopAfterEpoch(), CheckpointNotes(), EpochAdapter()]
