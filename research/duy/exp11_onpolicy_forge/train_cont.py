from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root")
import train_unsloth as T
from unsloth import FastLanguageModel, is_bfloat16_supported

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_v5d(model, adapter: Path) -> int:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(adapter / "adapter_model.safetensors"))
    cur = get_peft_model_state_dict(model)
    if set(cur) != set(sd):
        raise SystemExit(f"adapter keys differ: model {len(cur)} / v5d {len(sd)}; e.g. {sorted(set(cur) ^ set(sd))[:4]}")
    set_peft_model_state_dict(model, sd)
    after = get_peft_model_state_dict(model)
    bad = [k for k in sd if not torch.equal(after[k].detach().cpu().to(sd[k].dtype), sd[k])]
    if bad:
        raise SystemExit(f"{len(bad)} tensors not loaded, e.g. {bad[:3]}")
    return len(sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--init-adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="unsloth/Qwen3.5-4B")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=float, required=True)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--effective-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    import torch
    from transformers import Trainer, TrainingArguments

    cfg = json.load(open(a.init_adapter / "adapter_config.json"))
    assert (cfg["r"], cfg["lora_alpha"], cfg["lora_dropout"], cfg["bias"]) == (16, 16, 0, "none"), cfg
    model, processor = FastLanguageModel.from_pretrained(model_name=a.model, max_seq_length=a.max_len, dtype=None,
                                                         load_in_4bit=False, load_in_16bit=True, full_finetuning=False)
    tok = getattr(processor, "tokenizer", processor)
    model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", target_modules=TARGETS,
                                             use_gradient_checkpointing="unsloth", random_state=a.seed)
    n = load_v5d(model, a.init_adapter)
    print(f"[init] v5d adapter loaded: {n} tensors, all equal", flush=True)

    train = T.load_examples(a.data, tok, a.max_len)
    random.Random(a.seed).shuffle(train)
    probe = T.load_examples(a.probe, tok, a.max_len)
    n_sup = sum(sum(x != -100 for x in r["labels"]) for r in train)
    print(f"[data] {len(train)} rows, {sum(len(r['input_ids']) for r in train) / 1e6:.1f}M tokens, {n_sup / 1e3:.0f}k with loss",
          flush=True)
    collator = T.Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    def make(mb: int) -> Trainer:
        accum = max(1, a.effective_batch // mb)
        total = int(len(train) / (mb * accum) * a.epochs)
        targs = dict(
            output_dir=str(a.out / "checkpoints"), per_device_train_batch_size=mb, gradient_accumulation_steps=accum,
            num_train_epochs=a.epochs, max_steps=-1, learning_rate=a.lr, warmup_steps=max(1, int(0.03 * total)),
            lr_scheduler_type="cosine", weight_decay=0.01, optim="adamw_8bit", bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(), logging_steps=10, save_strategy="no", seed=a.seed, report_to="none",
            eval_strategy="no", per_device_eval_batch_size=1, group_by_length=True, remove_unused_columns=False,
            dataloader_num_workers=4)
        known = TrainingArguments.__dataclass_fields__
        return Trainer(model=model, args=TrainingArguments(**{k: v for k, v in targs.items() if k in known}),
                       train_dataset=train, eval_dataset=probe, data_collator=collator)

    mb, rep = a.micro_batch, {}
    while True:
        try:
            tr = make(mb)
            rep["probe_loss_before"] = tr.evaluate()["eval_loss"]
            print(f"[probe] loss before = {rep['probe_loss_before']:.4f} (micro-batch {mb})", flush=True)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            stats = tr.train()
            break
        except torch.OutOfMemoryError:
            print(f"[oom] micro-batch {mb} -> {mb // 2}; re-loading v5d", flush=True)
            del tr
            gc.collect()
            torch.cuda.empty_cache()
            if mb == 1:
                raise
            mb //= 2
            load_v5d(model, a.init_adapter)
    rep.update({"micro_batch": mb, "grad_accum": max(1, a.effective_batch // mb), "train_runtime_s": round(time.time() - t0),
                "train_loss": stats.training_loss, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                "gpu": torch.cuda.get_device_name(0)})
    rep["probe_loss_after"] = tr.evaluate()["eval_loss"]
    print(json.dumps(rep), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.out / "lora"))
    processor.save_pretrained(str(a.out / "lora"))
    (a.out / "train_report.json").write_text(json.dumps(rep, indent=1))
    (a.out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    print(f"[done] {a.out / 'lora'}", flush=True)


if __name__ == "__main__":
    main()
