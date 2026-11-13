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
    "r": 16, "alpha": 16, "lora_dropout": 0.0, "use_rslora": False, "target": "base128",
    "epochs": 2.0, "max_steps": -1, "lr": 2e-4, "scheduler": "cosine", "warmup_ratio": 0.03,
    "weight_decay": 0.01, "max_grad_norm": 1.0, "optim": "adamw_8bit",
    "batch_size": 1, "grad_accum": 8, "seed": 3407,
    "action_weight": 1.0, "behaviour_target": None, "source_weights": None,
    "min_row_weight": 0.4, "max_row_weight": 2.0,
    "eval_every_frac": None, "eval_max_rows": 400, "save_total_limit": 2, "select_by": "loss_action",
    "resume": "no", "no_merge": False, "strict_args": True, "token_cache": None,
}
LIST_OR_DICT = {"behaviour_target", "source_weights"}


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
    if cfg["target"] not in TARGET_PRESETS:
        raise ValueError(f"target must be one of {sorted(TARGET_PRESETS)}")
    if cfg["behaviour_target"]:
        s = sum(cfg["behaviour_target"].values())
        if not math.isclose(s, 1.0, abs_tol=1e-6):
            raise ValueError(f"behaviour_target must sum to 1, got {s}")
    if cfg["resume"] not in ("no", "auto"):
        raise ValueError("resume must be no | auto")
    return cfg


BEHAVIOURS = ("call", "stop", "ask", "no_call")
_USER = re.compile(r"<\|im_start\|>user\n(?!<tool_response>)")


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


def _find(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


KIND_PROMPT, KIND_THINK, KIND_ACTION = 0, 1, 2
FORMAT_VERSION = 1


def _segments(row):
    return row["segments"] if "segments" in row else [[row["prompt"], 0], [row["completion"], 1]]


def kinds_from_segments(segs, seg_ids, think_end):

    ids, kinds = [], []
    for (_, has_loss), t in zip(segs, seg_ids):
        ids += t
        if not has_loss:
            kinds += [KIND_PROMPT] * len(t)
            continue
        k = _find(t, think_end)
        cut = k + len(think_end) if k >= 0 else 0
        kinds += [KIND_THINK] * cut + [KIND_ACTION] * (len(t) - cut)
    return ids, kinds


def expand(ids, kinds, action_weight: float) -> dict:
    """Token ids + kinds -> labels (-100 on prompt), per-token loss weights and the action mask (plain lists)."""
    ids, kinds = [int(x) for x in ids], [int(x) for x in kinds]
    return {"input_ids": ids, "labels": [t if k else -100 for t, k in zip(ids, kinds)],
            "loss_weights": [0.0 if k == KIND_PROMPT else (1.0 if k == KIND_THINK else float(action_weight)) for k in kinds],
            "action_mask": [1 if k == KIND_ACTION else 0 for k in kinds]}


def encode_row(row: dict, encode, think_end: list[int], action_weight: float) -> dict:
    """One row with a one-text-at-a-time ``encode``; same result as the batched store (used by tests and checks)."""
    segs = _segments(row)
    return expand(*kinds_from_segments(segs, [encode(t) for t, _ in segs], think_end), action_weight)


class RowStore:
    """Rows as flat arrays (int32 ids, int8 kinds, int64 offsets) plus per-row metadata: about 5 bytes per token instead
    of about 58 for Python lists, and DataLoader workers share it without copying."""

    def __init__(self, ids, kinds, offsets, meta):
        import numpy as np
        self.ids = np.asarray(ids, dtype=np.int32)
        self.kinds = np.asarray(kinds, dtype=np.int8)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.meta = list(meta)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        return {"input_ids": self.ids[a:b], "kinds": self.kinds[a:b]}

    def subset(self, idx):
        import numpy as np
        idx = list(idx)
        ids = [self.ids[self.offsets[i]:self.offsets[i + 1]] for i in idx]
        kinds = [self.kinds[self.offsets[i]:self.offsets[i + 1]] for i in idx]
        return RowStore(np.concatenate(ids) if ids else [], np.concatenate(kinds) if kinds else [],
                        np.concatenate([[0], np.cumsum([len(x) for x in ids])]), [self.meta[i] for i in idx])

    def token_counts(self) -> dict:
        import numpy as np
        return {"input": int(len(self.ids)), "thinking": int(np.sum(self.kinds == KIND_THINK)),
                "action": int(np.sum(self.kinds == KIND_ACTION))}

    def save(self, stem):
        import numpy as np
        np.savez(str(stem) + ".npz", ids=self.ids, kinds=self.kinds, offsets=self.offsets)
        Path(str(stem) + ".meta.json").write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, stem):
        import numpy as np
        z = np.load(str(stem) + ".npz")
        meta = json.loads(Path(str(stem) + ".meta.json").read_text(encoding="utf-8"))
        return cls(z["ids"], z["kinds"], z["offsets"], meta)


def build_store(path, tokenize_batch, think_end, max_len: int, cache_dir=None, cache_key: str = "", log=print,
                chunk: int = 256) -> RowStore:

    import numpy as np
    stem = None
    if cache_dir:
        key = hashlib.sha256(
            f"{file_sha256(path)}|{cache_key}|{max_len}|{list(think_end)}|{FORMAT_VERSION}".encode()).hexdigest()
        stem = Path(cache_dir) / f"{Path(path).stem}_{key[:16]}"
        if Path(str(stem) + ".npz").is_file() and Path(str(stem) + ".meta.json").is_file():
            store = RowStore.load(stem)
            log(f"[data] {path}: {len(store)} rows from cache {stem}.npz")
            return store
    ids, kinds, lens, meta = [], [], [], []
    count = Counter()

    def flush(batch):
        texts = [t for r in batch for t, _ in _segments(r)]
        toks, k = tokenize_batch(texts), 0
        for r in batch:
            segs = _segments(r)
            row_ids, row_kinds = kinds_from_segments(segs, toks[k:k + len(segs)], think_end)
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
            ids.append(np.asarray(row_ids, dtype=np.int32))
            kinds.append(np.asarray(row_kinds, dtype=np.int8))
            lens.append(len(row_ids))
            meta.append({"id": r.get("id"), "source": r.get("source", "unknown"), "behaviour": beh})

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
    store = RowStore(np.concatenate(ids) if ids else [], np.concatenate(kinds) if kinds else [],
                     np.concatenate([[0], np.cumsum(lens)]), meta)
    log(f"[data] {path}: {len(store)} rows, {count['skipped']} longer than {max_len} tokens skipped, "
        f"behaviour inferred for {count['inferred']}")
    if stem is not None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        store.save(stem)
        log(f"[data] cached -> {stem}.npz")
    return store


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    """Pads a batch on the right. Items are RowStore items (``input_ids`` + ``kinds``, expanded here with
    ``action_weight``) or already expanded dicts (``input_ids``, ``labels``, ``loss_weights``, ``action_mask``)."""

    def __init__(self, pad_id: int, action_weight: float = 1.0):
        self.pad_id, self.action_weight = pad_id, action_weight

    def __call__(self, batch):
        import torch
        batch = [expand(b["input_ids"], b["kinds"], self.action_weight) if "kinds" in b else b for b in batch]
        n = max(len(b["input_ids"]) for b in batch)

        def pad(key, value):
            return torch.tensor([list(b[key]) + [value] * (n - len(b[key])) for b in batch])
        return {"input_ids": pad("input_ids", self.pad_id), "labels": pad("labels", -100),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
                "loss_weights": pad("loss_weights", 0.0).float(), "action_mask": pad("action_mask", 0)}


def token_nll(logits, labels, chunk: int = 2048):
    """Per-position next-token NLL (float32), shape labels[:, 1:]. Logits are upcast chunk by chunk to bound memory."""
    import torch
    import torch.nn.functional as F
    tgt = labels[:, 1:]
    out = torch.zeros(tgt.shape, dtype=torch.float32, device=logits.device)
    for s in range(0, tgt.size(1), chunk):
        e = min(tgt.size(1), s + chunk)
        lg = logits[:, s:e].float()
        out[:, s:e] = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt[:, s:e].reshape(-1),
                                      ignore_index=-100, reduction="none").view(tgt.size(0), e - s)
    return out


def weighted_loss(logits, labels, weights, num_items_in_batch=None):

    nll = token_nll(logits, labels)
    w = weights[:, 1:].to(nll.dtype) * (labels[:, 1:] != -100)
    denom = num_items_in_batch if num_items_in_batch is not None else (labels[:, 1:] != -100).sum()
    if hasattr(denom, "to"):
        denom = denom.to(nll.device)
    return (nll * w).sum() / denom


def make_trainer_class(base):

    import torch

    class SFTTrainer(base):
        row_w = None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            w = inputs.pop("loss_weights")
            inputs.pop("action_mask", None)
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = weighted_loss(out.logits, labels, w, num_items_in_batch)
            if (num_items_in_batch is not None and getattr(self.args, "average_tokens_across_devices", False)
                    and self.accelerator.num_processes > 1):
                loss = loss * self.accelerator.num_processes
            return (loss, out) if return_outputs else loss

        def _get_train_sampler(self, *args, **kwargs):
            if self.row_w is None:
                return super()._get_train_sampler(*args, **kwargs)
            from torch.utils.data import WeightedRandomSampler
            g = torch.Generator()
            g.manual_seed(self.args.seed)
            return WeightedRandomSampler(self.row_w, num_samples=len(self.train_dataset), replacement=True, generator=g)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            dl = self.get_eval_dataloader(eval_dataset)
            model = self.model
            was_training = model.training
            model.eval()
            dev = self.args.device
            sums = torch.zeros(4, dtype=torch.float64, device=dev)
            with torch.no_grad():
                for batch in dl:
                    batch = self._prepare_inputs(batch)
                    labels, act = batch.pop("labels"), batch.pop("action_mask")
                    batch.pop("loss_weights", None)
                    nll = token_nll(model(**batch).logits, labels).double()
                    sup = labels[:, 1:] != -100
                    a = (act[:, 1:] == 1) & sup
                    t = (act[:, 1:] == 0) & sup
                    sums += torch.stack([(nll * t).sum(), t.sum().double(), (nll * a).sum(), a.sum().double()])
            sums = self.accelerator.reduce(sums, reduction="sum")
            th, nt, ac, na = sums.tolist()
            metrics = {f"{metric_key_prefix}_loss": (th + ac) / max(1.0, nt + na),
                       f"{metric_key_prefix}_loss_thinking": th / max(1.0, nt),
                       f"{metric_key_prefix}_loss_action": ac / max(1.0, na)}
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            if was_training:
                model.train()
            return metrics

    return SFTTrainer


def make_callbacks(base_cls, out_dir: Path, is_main, log=print):
    """``base_cls`` is transformers.TrainerCallback. Line-by-line log file, a check that every LoRA family gets updated at
    the first optimizer step, and a copy of the adapter at the last step (``lora_last``)."""
    out_dir = Path(out_dir)

    class LineLog(base_cls):
        def on_log(self, args, state, control, logs=None, **kw):
            if is_main() and logs:
                with open(out_dir / "train.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    class LoraUpdated(base_cls):
        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step != 1 or model is None:
                return
            moved = Counter(); total = Counter()
            for n, p in model.named_parameters():
                if n.endswith("lora_B.default.weight"):
                    fam = lora_family(n)
                    total[fam] += 1
                    moved[fam] += int(p.detach().abs().sum().item() > 0)
            report = {f: f"{moved[f]}/{total[f]}" for f in total}
            log(f"[lora] families updated after step 1: {report}")
            dead = [f for f in total if moved[f] == 0]
            if dead:
                raise RuntimeError(f"LoRA families with no update after the first step: {dead} ({report})")

    class SaveLast(base_cls):
        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step == state.max_steps and model is not None and is_main():
                model.save_pretrained(str(out_dir / "lora_last"))

    return [LineLog(), LoraUpdated(), SaveLast()]
