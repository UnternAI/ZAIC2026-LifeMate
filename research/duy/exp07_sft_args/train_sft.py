from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path: Path, tok, max_len: int):
    rows, skipped, beh = [], 0, Counter()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        ids, lab = [], []
        for text, loss in r["segments"]:
            t = tok(text, add_special_tokens=False)["input_ids"]
            ids += t
            lab += t if loss else [-100] * len(t)
        if len(ids) > max_len:
            skipped += 1
            continue
        if len(ids) != r.get("n_tokens", len(ids)):
            raise SystemExit(f"{r['id']}: {len(ids)} tokens here, {r['n_tokens']} at render: tokenizer mismatch")
        beh[r["behaviour"]] += 1
        rows.append({"input_ids": ids, "labels": lab})
    print(f"[data] {len(rows)} sequences ({dict(beh)}), {skipped} longer than {max_len} dropped")
    return rows


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", default="unsloth/Qwen3.5-4B")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test, e.g. 5")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--save-steps", type=int, default=25, help="checkpoint every N optimizer steps")
    ap.add_argument("--resume", action="store_true", help="resume from the newest checkpoint under --out/checkpoints")
    ap.add_argument("--no-merge", action="store_true", help="save LoRA only, no merged 16-bit export")
    ap.add_argument("--list-modules", action="store_true", help="print linear module names and trainable count, exit")
    ap.add_argument("--merge-only", action="store_true", help="export --out/lora (a --no-merge run) to --out/merged_16bit")
    a = ap.parse_args()
    if a.merge_only:
        if not a.out:
            ap.error("--merge-only needs --out")
        model, processor = FastLanguageModel.from_pretrained(model_name=str(a.out / "lora"), max_seq_length=a.max_len,
                                                             dtype=None, load_in_4bit=False, load_in_16bit=True)
        model.save_pretrained_merged(str(a.out / "merged_16bit"), processor, save_method="merged_16bit")
        print(f"[done] merged -> {a.out / 'merged_16bit'}")
        return
    if not a.list_modules and not (a.data and a.out):
        ap.error("--data and --out are required unless --list-modules")

    from transformers import Trainer, TrainingArguments

    random.seed(a.seed)
    model, processor = FastLanguageModel.from_pretrained(model_name=a.model, max_seq_length=a.max_len, dtype=None,
                                                         load_in_4bit=False, load_in_16bit=True,
                                                         full_finetuning=False)
    tok = getattr(processor, "tokenizer", processor)
    model = FastLanguageModel.get_peft_model(model, r=a.r, lora_alpha=a.alpha, lora_dropout=0, bias="none",
                                             target_modules=TARGETS, use_gradient_checkpointing="unsloth",
                                             random_state=a.seed)
    if a.list_modules:
        import torch

        names = Counter(n.rsplit(".", 1)[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
        print("[modules] linear:", dict(names))
        model.print_trainable_parameters()
        return

    train = load_rows(a.data, tok, a.max_len)
    random.Random(a.seed).shuffle(train)
    n_loss = sum(sum(x != -100 for x in r["labels"]) for r in train)
    total = a.max_steps if a.max_steps > 0 else int(len(train) / (a.batch_size * a.grad_accum) * a.epochs)
    print(f"[data] {sum(len(r['input_ids']) for r in train) / 1e6:.2f}M tokens, {n_loss / 1e3:.1f}K loss tokens, "
          f"{total} optimizer steps")
    targs = dict(
        output_dir=str(a.out / "checkpoints"), per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, warmup_steps=max(1, int(0.03 * total)), lr_scheduler_type="cosine", weight_decay=0.01,
        optim="adamw_8bit", bf16=is_bfloat16_supported(), fp16=not is_bfloat16_supported(), logging_steps=10,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=2, seed=a.seed, data_seed=a.seed, report_to="none",
        group_by_length=True, remove_unused_columns=False, dataloader_num_workers=2)
    known = TrainingArguments.__dataclass_fields__
    dropped = sorted(k for k in targs if k not in known)
    if dropped:
        print(f"[args] transformers {__import__('transformers').__version__} lacks {dropped}: skipped")
    trainer = Trainer(model=model, args=TrainingArguments(**{k: v for k, v in targs.items() if k in known}),
                      train_dataset=train,
                      data_collator=Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id))
    stats = trainer.train(resume_from_checkpoint=True if a.resume else None)
    print(stats)

    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.out / "lora"))
    processor.save_pretrained(str(a.out / "lora"))
    if not a.no_merge:
        model.save_pretrained_merged(str(a.out / "merged_16bit"), processor, save_method="merged_16bit")
    (a.out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()} |
                                                      {"steps": total, "sequences": len(train), "loss_tokens": n_loss},
                                                      indent=1), encoding="utf-8")
    print(f"[done] LoRA -> {a.out / 'lora'}" + ("" if a.no_merge else f" | merged -> {a.out / 'merged_16bit'}"))


if __name__ == "__main__":
    main()
