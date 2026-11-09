from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported


def load_examples(path: Path, tok, max_len: int):
    rows, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            segs = r["segments"] if "segments" in r else [[r["prompt"], 0], [r["completion"], 1]]
            ids, lab = [], []
            for text, has_loss in segs:
                t = tok(text, add_special_tokens=False)["input_ids"]
                ids += t
                lab += t if has_loss else [-100] * len(t)
            if len(ids) > max_len:
                skipped += 1
                continue
            rows.append({"input_ids": ids, "labels": lab})
    print(f"[data] {len(rows)} ví dụ, bỏ {skipped} ví dụ dài hơn {max_len} token")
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
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--eval-data", type=Path, help="tuỳ chọn: jsonl cùng định dạng để đo loss validation")
    ap.add_argument("--model", default="unsloth/Qwen3.5-4B")
    ap.add_argument("--out", type=Path, default=Path("outputs/qwen35-4b-lifemate"))
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA (tiết kiệm VRAM; không khuyên cho Qwen3.5)")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="chạy thử nhanh, vd. 30")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--no-merge", action="store_true", help="chỉ lưu LoRA, không xuất bản merged 16-bit")
    a = ap.parse_args()

    import os

    from transformers import Trainer, TrainingArguments


    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    extra = {}
    if world > 1:
        import torch
        torch.cuda.set_device(local_rank)
        extra["device_map"] = {"": local_rank}
    model, processor = FastLanguageModel.from_pretrained(model_name=a.model, max_seq_length=a.max_len, dtype=None,
                                                         load_in_4bit=a.load_4bit, load_in_16bit=not a.load_4bit,
                                                         full_finetuning=False, **extra)
    tok = getattr(processor, "tokenizer", processor)
    model = FastLanguageModel.get_peft_model(
        model, r=a.r, lora_alpha=a.alpha, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed)

    train = load_examples(a.data, tok, a.max_len)
    random.Random(a.seed).shuffle(train)
    evals = load_examples(a.eval_data, tok, a.max_len) if a.eval_data else None
    n_sup = sum(sum(x != -100 for x in r["labels"]) for r in train)
    print(f"[data] {sum(len(r['input_ids']) for r in train) / 1e6:.1f}M token đầu vào, {n_sup / 1e3:.0f}k token có loss")

    total = a.max_steps if a.max_steps > 0 else int(len(train) / (a.batch_size * a.grad_accum * world) * a.epochs)
    print(f"[ddp] world={world} batch hiệu dụng={a.batch_size * a.grad_accum * world} tổng bước≈{total}", flush=True)
    targs = dict(
        output_dir=str(a.out / "checkpoints"), per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, warmup_steps=max(1, int(0.03 * total)), lr_scheduler_type="cosine", weight_decay=0.01,
        optim="adamw_8bit", bf16=is_bfloat16_supported(), fp16=not is_bfloat16_supported(),
        logging_steps=10, save_strategy="epoch", save_total_limit=2, seed=a.seed, report_to="none",
        eval_strategy="epoch" if evals else "no", per_device_eval_batch_size=1,
        group_by_length=True, remove_unused_columns=False, dataloader_num_workers=2,
        **({"ddp_find_unused_parameters": False} if world > 1 else {}))
    known = TrainingArguments.__dataclass_fields__
    dropped = sorted(k for k in targs if k not in known)
    if dropped:
        print(f"[args] transformers {__import__('transformers').__version__} không có: {dropped} -> bỏ qua")
    args = TrainingArguments(**{k: v for k, v in targs.items() if k in known})
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=evals,
                      data_collator=Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id))
    stats = trainer.train()
    print(stats)
    if not trainer.is_world_process_zero():
        return

    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.out / "lora"))
    processor.save_pretrained(str(a.out / "lora"))
    if not a.no_merge:
        model.save_pretrained_merged(str(a.out / "merged_16bit"), processor, save_method="merged_16bit")
    (a.out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1), encoding="utf-8")
    print(f"[done] LoRA -> {a.out / 'lora'}" + ("" if a.no_merge else f" | merged -> {a.out / 'merged_16bit'}"))


if __name__ == "__main__":
    main()
