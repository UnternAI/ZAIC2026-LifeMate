from __future__ import annotations

import argparse
import json
import math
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
    ap.add_argument("--grad-ckpt", choices=["unsloth", "true", "false"],
                    help="gradient checkpointing (default unsloth); false = faster, more memory")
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
    ap.add_argument("--sampler", choices=list(C.SAMPLERS), help="random | weighted | stratified | replay")
    ap.add_argument("--replay-data", type=Path, help="sampler replay: the OLD training rows; --data holds the NEW rows. "
                    "Every epoch = all new rows + a rotating slice of the old rows")
    ap.add_argument("--replay-share", type=float, help="sampler replay: share of old rows in an epoch (default 0.4)")
    ap.add_argument("--exclude-ids", help="files (comma separated) of session ids that must not be trained: id lists "
                    "such as configs/holdout_0.txt or SFT JSONL files; rows of those sessions are dropped")
    ap.add_argument("--source-share", help="stratified: fixed shares, e.g. train_asr=0.45,hammer=0.25,...")
    ap.add_argument("--source-max-share", help="stratified: caps on natural shares, e.g. synthetic=0.15")
    ap.add_argument("--samples-per-epoch", type=int, help="stratified: rows drawn per epoch (default: number of rows)")
    ap.add_argument("--max-repeat", type=float, help="stratified: max draws of one row per epoch (>= 1)")
    ap.add_argument("--group-cap", type=int, help="stratified: max draws of one (session, step) per epoch")
    ap.add_argument("--exclude-groups", help="drop training rows whose 'group' label is listed, e.g. "
                    "action_only,response_only (ablation: no masked rows) or reused_old")
    ap.add_argument("--loss-mode", choices=list(C.LOSS_MODES),
                    help="token_pool = stock loss (optionally --action-weight); per_part = one mean per part per row")
    ap.add_argument("--loss-weights", help="per_part shares, e.g. think=0.35,decide=0.15,name=0.15,args=0.3")
    ap.add_argument("--select-by", help="last (default: the final step) or the dev metric that picks the best "
                    "checkpoint: loss_action, loss, part_<part> (lower is better) or acc_action, acc_values, acc_name, "
                    "acc_decide (higher is better)")
    ap.add_argument("--dev-frac", type=float, help="without --eval-data: hold out this fraction of rows as whole "
                    "sessions (every step and variant of an id) for dev, e.g. 0.05")
    ap.add_argument("--dev-seed", type=int, help="seed of the session split (default 3407)")
    ap.add_argument("--eval-every-frac", help="evaluate and save every this fraction of the steps, or 'epoch'")
    ap.add_argument("--eval-max-rows", type=int)
    ap.add_argument("--save-total-limit", type=int)
    ap.add_argument("--resume", choices=["no", "auto"])
    ap.add_argument("--stop-after-epoch", type=int, help="stop at the end of epoch N keeping the schedule; rerun the "
                    "same command and --out to continue (a run resumed at or after epoch N does not stop again)")
    ap.add_argument("--save-every-frac", type=float, help="also save a resume checkpoint every this fraction of an "
                    "epoch (e.g. 0.25); epoch adapters go to epochs/epoch-K")
    ap.add_argument("--init-adapter", help="warm start: load this LoRA adapter (same r / alpha / target), then train "
                    "with a new optimizer and schedule, e.g. on new synthetic data")
    ap.add_argument("--force-resume", action="store_true", default=None,
                    help="resume even if the checkpoint fingerprint differs (data, schedule or LoRA changed)")
    ap.add_argument("--no-merge", action="store_true", default=None, help="only save LoRA, no merged 16-bit copy")
    ap.add_argument("--token-cache", help="directory for tokenized data, keyed by sha256 of the data")
    ap.add_argument("--prepare-only", action="store_true",
                    help="tokenize --data / --eval-data into --token-cache with the base tokenizer, then exit (no GPU)")
    a = vars(ap.parse_args())
    prepare = a.pop("prepare_only")
    return a.pop("config"), {k: (str(v) if isinstance(v, Path) else v) for k, v in a.items()}, prepare


def load_data(cfg, tok, log):

    def batch(texts):
        enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True)
        return list(zip(enc["input_ids"], enc["offset_mapping"]))
    key = f"{cfg['model']}@{cfg['revision']}"
    train = C.build_store(cfg["data"], batch, cfg["max_len"], cfg["token_cache"], key, log)
    from collections import Counter
    log(f"[data] rows per group: {dict(sorted(Counter(m.get('group') for m in train.meta).items(), key=str))}")
    if cfg["exclude_groups"]:
        keep = [i for i, m in enumerate(train.meta) if m.get("group") not in cfg["exclude_groups"]]
        log(f"[data] exclude_groups {cfg['exclude_groups']}: {len(train)} -> {len(keep)} rows")
        if not keep:
            raise SystemExit("exclude_groups removed every training row")
        train = train.subset(keep)
    if cfg["replay_data"]:
        return load_replay_data(cfg, train, batch, key, log)
    if cfg["exclude_ids"]:
        train = C.drop_lineage(train, set().union(*(C.read_ids(p) for p in cfg["exclude_ids"])), "train", log)
    evals = None
    if cfg["dev_frac"] and not cfg["eval_data"]:
        tr, dv, dev_ids = C.split_dev_sessions(train.meta, float(cfg["dev_frac"]), cfg["dev_seed"])
        evals, train = train.subset(dv), train.subset(tr)
        log(f"[data] dev split by session: {len(dev_ids)} sessions, {len(evals)} dev rows, {len(train)} train rows "
            f"(dev_frac {cfg['dev_frac']}, seed {cfg['dev_seed']}); dev behaviour "
            f"{dict(sorted(Counter(m['behaviour'] for m in evals.meta).items()))}")
        cfg["dev_ids"] = dev_ids
        if cfg["eval_max_rows"] and len(evals) > cfg["eval_max_rows"]:
            import random
            evals = evals.subset(sorted(random.Random(cfg["seed"]).sample(range(len(evals)), cfg["eval_max_rows"])))
            log(f"[data] dev subsampled to {len(evals)} rows (seed {cfg['seed']})")
    elif cfg["eval_data"]:
        evals = C.build_store(cfg["eval_data"], batch, cfg["max_len"], cfg["token_cache"], key, log)
        if cfg["eval_max_rows"] and len(evals) > cfg["eval_max_rows"]:
            import random
            evals = evals.subset(sorted(random.Random(cfg["seed"]).sample(range(len(evals)), cfg["eval_max_rows"])))
            log(f"[data] dev subsampled to {len(evals)} rows (seed {cfg['seed']})")
    return train, evals


def load_replay_data(cfg, new, batch, key, log):

    from collections import Counter
    old = C.build_store(cfg["replay_data"], batch, cfg["max_len"], cfg["token_cache"], key, log)
    if cfg["exclude_groups"]:
        old = old.subset([i for i, m in enumerate(old.meta) if m.get("group") not in cfg["exclude_groups"]])
    banned = set().union(*(C.read_ids(p) for p in cfg["exclude_ids"])) if cfg["exclude_ids"] else set()
    evals = {}
    if cfg["eval_data"]:
        evals["old"] = C.build_store(cfg["eval_data"], batch, cfg["max_len"], cfg["token_cache"], key, log)
        banned |= {x for m in evals["old"].meta for x in C.lineage(m)}
    if banned:
        new, old = C.drop_lineage(new, banned, "new rows", log), C.drop_lineage(old, banned, "replay rows", log)
    if cfg["dev_frac"]:
        tr, dv, dev_ids = C.split_dev_sessions(new.meta, float(cfg["dev_frac"]), cfg["dev_seed"])
        evals["new"], new = new.subset(dv), new.subset(tr)
        cfg["dev_ids"] = dev_ids
        old = C.drop_lineage(old, {x for m in evals["new"].meta for x in C.lineage(m)}, "replay rows (new dev)", log)
    for name, ev in list(evals.items()):
        if cfg["eval_max_rows"] and len(ev) > cfg["eval_max_rows"]:
            import random
            evals[name] = ev.subset(sorted(random.Random(cfg["seed"]).sample(range(len(ev)), cfg["eval_max_rows"])))
    train = C.RowStore.concat([new, old], pools=list(C.POOLS))
    mix = lambda st: dict(sorted(Counter(m["behaviour"] for m in st.meta).items()))
    log(f"[data] replay mode: {len(new)} new rows {mix(new)} + {len(old)} old rows {mix(old)}; dev "
        f"{ {k: len(v) for k, v in evals.items()} }")
    return train, (evals or None)


def main():
    config_path, cli_args, prepare_only = cli()
    cfg = C.load_config(config_path, cli_args)
    if not cfg["data"]:
        sys.exit("--data (or data: in the YAML) is required")
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    if cfg["token_cache"] is None:
        cfg["token_cache"] = str(out / "token_cache")
    if prepare_only:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
        load_data(cfg, getattr(tok, "tokenizer", tok), lambda m: print(m, flush=True))
        return

    os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

    from unsloth import FastLanguageModel, is_bfloat16_supported
    import torch
    import transformers
    from transformers import Trainer, TrainerCallback, TrainingArguments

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
        use_gradient_checkpointing={"unsloth": "unsloth", "true": True, "false": False}[str(cfg["grad_ckpt"]).lower()],
        random_state=cfg["seed"])
    lora = C.check_lora_pairs([n for n, _ in model.named_parameters()], cfg["target"])
    log(f"[lora] target {cfg['target']}: {lora}")
    import importlib.util as _iu
    log(f"[speed] grad_ckpt {cfg['grad_ckpt']}; kernels: causal_conv1d {bool(_iu.find_spec('causal_conv1d'))}, "
        f"fla {bool(_iu.find_spec('fla'))}")

    resume = None
    if cfg["resume"] == "auto":
        resume = C.last_complete_checkpoint(out / "checkpoints")
    init = None
    if cfg["init_adapter"] and resume:
        log(f"[init] {resume} exists: resuming it; init_adapter is not applied again (its weights are in the checkpoint)")
    elif cfg["init_adapter"]:
        init = C.load_init_adapter(model, cfg["init_adapter"], C.TARGET_PRESETS[cfg["target"]], cfg["r"], cfg["alpha"], log)

    train, evals = load_data(cfg, tok, log)
    sampler, row_w, mix = None, None, None
    if cfg["sampler"] == "stratified":
        from training_code.sft_sampler import StratifiedSampler
        sampler = StratifiedSampler(
            train.meta, behaviour_target=cfg["behaviour_target"], source_share=cfg["source_share"],
            source_max_share=cfg["source_max_share"], source_groups=cfg["source_groups"], by_step=cfg["sampler_by_step"],
            samples_per_epoch=cfg["samples_per_epoch"], max_repeat=cfg["max_repeat"], group_cap=cfg["group_cap"],
            seed=cfg["seed"], strict=cfg["sampler_strict"])
        mix = sampler.report
        first = sampler.epoch_indices(0)
        log(f"[sampler] plan {json.dumps(mix)}")
        log(f"[sampler] epoch 0: {json.dumps(sampler.last_stats)}")
        del first
    elif cfg["sampler"] == "replay":
        from training_code.sft_sampler import ReplaySampler
        sampler = ReplaySampler(train.meta, replay_share=cfg["replay_share"], seed=cfg["seed"])
        mix = sampler.report
        sampler.epoch_indices(0)
        log(f"[sampler] replay {json.dumps(mix)}")
        log(f"[sampler] epoch 0: {json.dumps(sampler.last_stats)}")
    elif cfg["sampler"] == "weighted":
        row_w, mix = C.row_weights(train, cfg["behaviour_target"], cfg["source_weights"],
                                   cfg["min_row_weight"], cfg["max_row_weight"])
        log(f"[sampler] weighted, with replacement: {json.dumps(mix)}")
    tc = train.token_counts()
    n_sup = tc["thinking"] + tc["action"]
    log(f"[data] {tc['input'] / 1e6:.1f}M input tokens, {n_sup / 1e3:.0f}k supervised, "
        f"action share {tc['action'] / max(1, n_sup):.1%} of supervised tokens")

    per_update = cfg["batch_size"] * cfg["grad_accum"] * world
    per_epoch = len(sampler) if sampler is not None else len(train)
    total = cfg["max_steps"] if cfg["max_steps"] > 0 else int(per_epoch / per_update * cfg["epochs"])
    steps_per_epoch = math.ceil(per_epoch / per_update)
    by_epoch = cfg["eval_every_frac"] == "epoch"
    every = (max(1, int(total * cfg["eval_every_frac"])) if (cfg["eval_every_frac"] and evals and not by_epoch)
             else None)
    log(f"[run] world={world} rows per update={per_update} total steps~{total} eval/save every "
        f"{'epoch' if by_epoch else every}")

    targs = dict(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        learning_rate=cfg["lr"], warmup_steps=max(1, int(cfg["warmup_ratio"] * total)),
        lr_scheduler_type=cfg["scheduler"], weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"],
        optim=cfg["optim"], bf16=is_bfloat16_supported(), fp16=not is_bfloat16_supported(),
        logging_steps=10, seed=cfg["seed"], report_to="none", per_device_eval_batch_size=1,
        remove_unused_columns=False, dataloader_num_workers=2, train_sampling_strategy="random",
        **({"ddp_find_unused_parameters": False} if world > 1 else {}))
    select = cfg["select_by"] != "last"
    if select and isinstance(evals, dict):
        raise SystemExit("several dev sets (old / new): keep select_by last and choose the epoch with the agent")
    if select and not evals:
        raise SystemExit(f"--select-by {cfg['select_by']} needs dev rows: pass --eval-data or --dev-frac")
    if select and not (every or by_epoch):
        raise SystemExit("--select-by needs --eval-every-frac (evaluate and save on the same steps)")
    sched = (dict(eval_strategy="epoch", save_strategy="epoch") if by_epoch else
             dict(eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every))
    if by_epoch and not evals:
        sched = dict(eval_strategy="no", save_strategy="epoch")
    if (every or by_epoch) and not select:
        targs.update(**sched, save_total_limit=cfg["save_total_limit"])
    elif every or by_epoch:
        targs.update(**sched, save_total_limit=cfg["save_total_limit"], load_best_model_at_end=True,
                     metric_for_best_model=cfg["select_by"],
                     greater_is_better=C.select_greater_is_better(cfg["select_by"]))
        log(f"[run] keep the checkpoint with the {'highest' if C.select_greater_is_better(cfg['select_by']) else 'lowest'}"
            f" eval_{cfg['select_by']} -> lora_best/ (final step -> lora_last/)")
    else:
        targs.update(eval_strategy="epoch" if evals else "no", save_strategy="epoch",
                     save_total_limit=cfg["save_total_limit"])
    if cfg["save_every_frac"]:
        save_steps = max(1, round(steps_per_epoch * cfg["save_every_frac"]))
        targs.update(save_strategy="steps", save_steps=save_steps)
        log(f"[run] resume checkpoint every {save_steps} steps ({cfg['save_every_frac']} epoch), keep "
            f"{cfg['save_total_limit']}; epoch adapters -> {out / 'epochs'}")
    known = TrainingArguments.__dataclass_fields__
    dropped = sorted(k for k in targs if k not in known)
    if dropped:
        msg = f"transformers {transformers.__version__} has no TrainingArguments {dropped}"
        if cfg["strict_args"]:
            raise SystemExit(msg)
        log(f"[args] {msg} -> ignored")
    args = TrainingArguments(**{k: v for k, v in targs.items() if k in known})

    data_sha = C.file_sha256(cfg["data"])
    fp_extra = {"exclude_ids_sha256": [C.file_sha256(p) for p in cfg["exclude_ids"]]}
    if cfg["replay_data"]:
        pools = {p: sum(1 for m in train.meta if m.get("pool") == p) for p in C.POOLS}
        fp_extra.update(replay_sha256=C.file_sha256(cfg["replay_data"]), rows_new=pools["new"], rows_replay=pools["replay"])
    eval_sha = C.file_sha256(cfg["eval_data"]) if cfg["eval_data"] else None
    saved_fp_path = Path(resume) / "run_fingerprint.json" if resume else None
    saved = json.loads(saved_fp_path.read_text(encoding="utf-8")) if saved_fp_path and saved_fp_path.is_file() else None
    if init:
        init_sha = init["sha256"]
    elif resume:
        init_sha = (saved or {}).get("init_adapter_sha256")
        if cfg["init_adapter"] and Path(cfg["init_adapter"]).is_dir():
            init_sha = C.adapter_sha256(cfg["init_adapter"])
        elif cfg["init_adapter"]:
            log(f"[resume] init_adapter {cfg['init_adapter']} not found here: not needed, the checkpoint has the weights")
    else:
        init_sha = None
    fp = C.run_fingerprint(cfg, world=world, rows=len(train), data_sha=data_sha, eval_sha=eval_sha, init_sha=init_sha,
                           extra=fp_extra)
    if resume:
        if saved is not None:
            hard, soft = C.fingerprint_mismatch(saved, fp)
            for k, (a_, b_) in soft.items():
                log(f"[resume] note: {k} was {a_}, now {b_}")
            if hard:
                msg = "; ".join(f"{k}: {a_} -> {b_}" for k, (a_, b_) in hard.items())
                if not cfg["force_resume"]:
                    raise SystemExit(f"[resume] {resume} belongs to a different run ({msg}). Use a new --out (or "
                                     f"--init-adapter {resume} to warm start from it), or --force-resume.")
                log(f"[resume] FORCED despite: {msg}")
        else:
            if cfg["sampler"] == "weighted" and not cfg["force_resume"]:
                raise SystemExit(f"[resume] {resume} has no run_fingerprint.json: the weighted draw algorithm cannot "
                                 "be verified. Use a new --out with --init-adapter to warm start, or --force-resume "
                                 "to explicitly accept a changed continuation.")
            log(f"[resume] {resume} has no run_fingerprint.json (saved before this check existed): make sure the data "
                f"file, epochs, lr, rows per update and LoRA settings are the ones of that run")

    Trainer_ = C.make_trainer_class(Trainer)
    trainer = Trainer_(model=model, args=args, train_dataset=train, eval_dataset=evals,
                       data_collator=C.Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                                                cfg["action_weight"]),
                       callbacks=C.make_callbacks(TrainerCallback, out, is_main, log,
                                                  stop_after_epoch=cfg["stop_after_epoch"], fingerprint=fp,
                                                  epoch_adapters=bool(cfg["save_every_frac"])))
    mean_args = train.mean_args()
    trainer.configure_loss(cfg["loss_mode"], cfg["loss_weights"], mean_args, cfg["arg_key_weight"], cfg["max_arg_factor"])
    log(f"[loss] mode {cfg['loss_mode']}" + (f", weights {cfg['loss_weights']}, mean args per call {mean_args:.2f}"
                                               if cfg["loss_mode"] == "per_part" else f", action_weight {cfg['action_weight']}"))
    trainer.epoch_sampler, trainer.row_w = sampler, row_w

    if resume:
        log(f"[run] resume from {resume}")
    stats = trainer.train(resume_from_checkpoint=resume)
    log(str(stats))
    if not trainer.is_world_process_zero():
        return

    stopped = trainer.state.global_step < trainer.state.max_steps
    if stopped:
        part = {"status": "stopped", "global_step": trainer.state.global_step, "max_steps": trainer.state.max_steps,
                "epoch": trainer.state.epoch, "checkpoint": C.last_complete_checkpoint(out / "checkpoints"),
                "fingerprint": fp, "data_sha256": data_sha, "eval_sha256": eval_sha, "rows": len(train),
                "evals": [h for h in trainer.state.log_history if any(k.startswith("eval_") for k in h)]}
        (out / "partial_run.json").write_text(json.dumps(part, indent=1, default=str), encoding="utf-8")
        log(f"[done] stopped at step {trainer.state.global_step}/{trainer.state.max_steps} (epoch {trainer.state.epoch:.2f})"
            f": NOT a finished run, so no lora/ and no merge. Adapter of this point: {part['checkpoint']}. Rerun the same "
            f"command and output folder to continue the same schedule.")
        return
    (out / "partial_run.json").unlink(missing_ok=True)

    best_dir = out / ("lora_best" if ((every or by_epoch) and select) else "lora")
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
              "data_sha256": data_sha, "eval_sha256": eval_sha,
              "rows": len(train), "tokens": tc,
              "eval_rows": ({k: len(v) for k, v in evals.items()} if isinstance(evals, dict)
                            else len(evals) if evals is not None else 0),
              "total_steps": total, "world": world, "init_adapter": init, "fingerprint": fp,
              "stopped_at": {"global_step": trainer.state.global_step, "epoch": trainer.state.epoch,
                             "max_steps": trainer.state.max_steps}}
    (out / "train_args.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    log(f"[done] LoRA -> {best_dir}" + (f" | last -> {out / 'lora_last'}" if ((every or by_epoch) and select) else "")
        + f" | checkpoints -> {out / 'checkpoints'}")


if __name__ == "__main__":
    main()
