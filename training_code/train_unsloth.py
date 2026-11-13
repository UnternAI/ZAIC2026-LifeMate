from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_code import sft_core as C


def cli() -> tuple[str | None, dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML with any keys of sft_core.DEFAULTS; CLI flags override it")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--eval-data", type=Path, help="dev rows in the same format (never trained on)")
    ap.add_argument("--model")
    ap.add_argument("--revision", help="pinned revision of the base checkpoint")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--load-4bit", action="store_true", default=None, help="QLoRA (not advised for Qwen3.5)")
    ap.add_argument("--r", type=int)
    ap.add_argument("--alpha", type=int)
    ap.add_argument("--target", choices=sorted(C.TARGET_PRESETS))
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--max-steps", type=int, help="short trial, e.g. 30")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--warmup-ratio", type=float)
    ap.add_argument("--optim")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--action-weight", type=float, help="loss weight of tokens after </think> (thinking stays 1)")
    ap.add_argument("--behaviour-target", help="e.g. call=0.70,stop=0.22,ask=0.05,no_call=0.03")
    ap.add_argument("--source-weights", help="e.g. synthetic=0.5")
    ap.add_argument("--eval-every-frac", type=float, help="evaluate and save every this fraction of the steps")
    ap.add_argument("--eval-max-rows", type=int)
    ap.add_argument("--save-total-limit", type=int)
    ap.add_argument("--resume", choices=["no", "auto"])
    ap.add_argument("--no-merge", action="store_true", default=None, help="only save LoRA, no merged 16-bit copy")
    a = vars(ap.parse_args())
    return a.pop("config"), {k: (str(v) if isinstance(v, Path) else v) for k, v in a.items()}


def main():
    config_path, cli_args = cli()
    cfg = C.load_config(config_path, cli_args)
    if not cfg["data"]:
        sys.exit("--data (or data: in the YAML) is required")
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

    from unsloth import FastLanguageModel, is_bfloat16_supported
    import torch
    import transformers
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = lambda: rank == 0
    log = (lambda m: print(m, flush=True)) if is_main() else (lambda m: None)

    extra = {}
    if world > 1:
        torch.cuda.set_device(local_rank)
        extra["device_map"] = {"": local_rank}
    if cfg["revision"]:
        extra["revision"] = cfg["revision"]
    model, processor = FastLanguageModel.from_pretrained(
        model_name=cfg["model"], max_seq_length=cfg["max_len"], dtype=None, load_in_4bit=cfg["load_4bit"],
        load_in_16bit=not cfg["load_4bit"], full_finetuning=False, **extra)
    tok = getattr(processor, "tokenizer", processor)
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["lora_dropout"], bias="none",
        target_modules=C.TARGET_PRESETS[cfg["target"]], use_rslora=cfg["use_rslora"],
        use_gradient_checkpointing="unsloth", random_state=cfg["seed"])
    lora = C.check_lora_pairs([n for n, _ in model.named_parameters()], cfg["target"])
    log(f"[lora] target {cfg['target']}: {lora}")

    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    think_end = encode("</think>")
    train = C.load_rows(cfg["data"], encode, think_end, cfg["action_weight"], cfg["max_len"], log)
    evals = None
    if cfg["eval_data"]:
        evals = C.load_rows(cfg["eval_data"], encode, think_end, 1.0, cfg["max_len"], log)
        if cfg["eval_max_rows"] and len(evals) > cfg["eval_max_rows"]:
            import random
            evals = random.Random(cfg["seed"]).sample(evals, cfg["eval_max_rows"])
            log(f"[data] dev subsampled to {len(evals)} rows (seed {cfg['seed']})")
    sampling = bool(cfg["behaviour_target"] or cfg["source_weights"])
    row_w, mix = C.row_weights(train, cfg["behaviour_target"], cfg["source_weights"],
                               cfg["min_row_weight"], cfg["max_row_weight"])
    log(f"[data] behaviour mix {json.dumps(mix)}")
    n_sup = sum(sum(x != -100 for x in r["labels"]) for r in train)
    n_act = sum(sum(r["action_mask"]) for r in train)
    log(f"[data] {sum(len(r['input_ids']) for r in train) / 1e6:.1f}M input tokens, {n_sup / 1e3:.0f}k supervised, "
        f"action share {n_act / max(1, n_sup):.1%} of supervised tokens")

    per_update = cfg["batch_size"] * cfg["grad_accum"] * world
    total = cfg["max_steps"] if cfg["max_steps"] > 0 else int(len(train) / per_update * cfg["epochs"])
    every = max(1, int(total * cfg["eval_every_frac"])) if (cfg["eval_every_frac"] and evals) else None
    log(f"[run] world={world} rows per update={per_update} total steps~{total} eval/save every {every}")

    targs = dict(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        learning_rate=cfg["lr"], warmup_steps=max(1, int(cfg["warmup_ratio"] * total)),
        lr_scheduler_type=cfg["scheduler"], weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        optim=cfg["optim"], bf16=is_bfloat16_supported(), fp16=not is_bfloat16_supported(),
        logging_steps=10, seed=cfg["seed"], report_to="none", per_device_eval_batch_size=1,
        remove_unused_columns=False, dataloader_num_workers=2, train_sampling_strategy="random",
        **({"ddp_find_unused_parameters": False} if world > 1 else {}))
    if every:
        targs.update(eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every,
                     save_total_limit=cfg["save_total_limit"], load_best_model_at_end=True,
                     metric_for_best_model=cfg["select_by"], greater_is_better=False)
    else:
        targs.update(eval_strategy="epoch" if evals else "no", save_strategy="epoch",
                     save_total_limit=cfg["save_total_limit"])
    known = TrainingArguments.__dataclass_fields__
    dropped = sorted(k for k in targs if k not in known)
    if dropped:
        msg = f"transformers {transformers.__version__} has no TrainingArguments {dropped}"
        if cfg["strict_args"]:
            raise SystemExit(msg)
        log(f"[args] {msg} -> ignored")
    args = TrainingArguments(**{k: v for k, v in targs.items() if k in known})

    Trainer_ = C.make_trainer_class(Trainer)
    trainer = Trainer_(model=model, args=args, train_dataset=train, eval_dataset=evals,
                       data_collator=C.Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
                       callbacks=C.make_callbacks(TrainerCallback, out, is_main, log))
    trainer.model_accepts_loss_kwargs = True
    if sampling:
        trainer.row_w = row_w

    resume = None
    if cfg["resume"] == "auto" and (out / "checkpoints").is_dir():
        resume = get_last_checkpoint(str(out / "checkpoints"))
        log(f"[run] resume from {resume}")
    stats = trainer.train(resume_from_checkpoint=resume)
    log(str(stats))
    if not trainer.is_world_process_zero():
        return

    best_dir = out / ("lora_best" if every else "lora")
    model.save_pretrained(str(best_dir))
    processor.save_pretrained(str(best_dir))
    best = {"best_checkpoint": trainer.state.best_model_checkpoint, "best_metric": trainer.state.best_metric,
            "select_by": f"eval_{cfg['select_by']}", "global_step": trainer.state.global_step,
            "evals": [h for h in trainer.state.log_history if any(k.startswith("eval_") for k in h)]}
    (out / "best_checkpoint.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    if not cfg["no_merge"]:
        model.save_pretrained_merged(str(out / "merged_16bit"), processor, save_method="merged_16bit")

    from importlib import metadata
    (out / "pip_freeze.txt").write_text(
        "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())), encoding="utf-8")
    record = {"config": cfg, "config_file": config_path, "lora": lora, "behaviour_mix": mix,
              "data_sha256": C.file_sha256(cfg["data"]),
              "eval_sha256": C.file_sha256(cfg["eval_data"]) if cfg["eval_data"] else None,
              "rows": len(train), "eval_rows": len(evals or []), "total_steps": total, "world": world}
    (out / "train_args.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    log(f"[done] LoRA -> {best_dir}" + (f" | last -> {out / 'lora_last'}" if every else ""))


if __name__ == "__main__":
    main()
