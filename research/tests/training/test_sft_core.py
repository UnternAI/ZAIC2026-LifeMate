import copy
import json
from pathlib import Path

import pytest

from training_code import sft_core as C

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[2]
K = C


def batch_tok(texts):
    return [tok(t) for t in texts]


def row(prompt, completion, **kw):
    return {"id": kw.pop("id", "r"), "segments": [[prompt, 0], [completion, 1]], **kw}


def test_encode_row_keeps_prompt_out_and_numbers_arguments():
    x = C.encode_row(row("hi ", CALL2), tok)
    assert x["kinds"][:3] == [K.K_PROMPT] * 3 and len(x["input_ids"]) == len(x["kinds"]) == len(x["args"])
    assert x["n_args"] == 2 and x["parsed"] and max(x["args"]) == 2


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return transformers.LlamaForCausalLM(cfg)


def collate(rows, action_weight=1.0):
    return C.Collator(0, action_weight)([C.encode_row(r, tok) for r in rows])


def test_token_pool_action_weight_adds_only_action_tokens_and_chunking_is_exact():
    m = tiny_model()
    b1, b2 = collate([row("abcdef", CALL2)], 1.0), collate([row("abcdef", CALL2)], 2.0)
    logits = m(input_ids=b1["input_ids"]).logits
    nll = C.token_nll(logits, b1["labels"])
    act = b1["kinds"][:, 1:] > K.K_THINK
    n = (b1["labels"][:, 1:] != -100).sum()
    l1 = C.weighted_loss(logits, b1["labels"], b1["loss_weights"], n)
    l2 = C.weighted_loss(logits, b2["labels"], b2["loss_weights"], n)
    assert torch.allclose(l2 - l1, nll[act].sum() / n, atol=1e-5)
    small, hits = C.token_nll(logits, b1["labels"], chunk=3, with_hits=True)
    assert torch.allclose(small, nll) and hits.shape == nll.shape and hits.dtype == torch.bool


def _t(x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype)


def test_row_parts_do_not_depend_on_the_length_of_a_part():
    kinds = _t([1, 2, 3, 5], torch.long); args = _t([0, 0, 0, 1], torch.long); nll = _t([2.0, 1.0, 3.0, 4.0])
    long_k = _t([1] * 9 + [2, 3, 5, 5, 5], torch.long); long_a = _t([0] * 11 + [1, 1, 1], torch.long)
    long_n = _t([2.0] * 9 + [1.0, 3.0, 4.0, 4.0, 4.0])
    a, b = C.row_parts(nll, kinds, args, 1.0), C.row_parts(long_n, long_k, long_a, 1.0)
    assert {k: round(v.item(), 5) for k, v in a.items()} == {k: round(v.item(), 5) for k, v in b.items()}


def test_row_parts_argument_cap_and_reply_row():
    kinds = _t([5] * 8, torch.long); args = _t(list(range(1, 9)), torch.long); nll = _t([1.0] * 8)

    assert C.row_parts(nll, kinds, args, mean_args=2.0, key_weight=0.3, max_arg_factor=3.0)["args"].item() == \
        pytest.approx(0.7 * 6 / 2)
    p = C.row_parts(_t([1.0, 2.0, 4.0, 4.0]), _t([1, 2, 8, 8], torch.long), _t([0] * 4, torch.long), 1.0)
    assert set(p) == {"think", "decide", "reply"} and p["reply"].item() == pytest.approx(4.0)


def _args(out, **kw):
    base = dict(output_dir=str(out), per_device_train_batch_size=1, gradient_accumulation_steps=4, max_steps=6,
                learning_rate=1e-2, lr_scheduler_type="constant", optim="adamw_torch", report_to="none",
                remove_unused_columns=False, use_cpu=True, seed=3, logging_steps=1, save_strategy="no",
                train_sampling_strategy="random", dataloader_num_workers=0)
    base.update(kw)
    return transformers.TrainingArguments(**base)


def _lora_model(seed=0):
    peft = pytest.importorskip("peft")
    m = tiny_model(seed)
    return peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=4, lora_dropout=0.0,
                                                  target_modules=["q_proj", "v_proj", "gate_proj", "down_proj"]))


def _lora_trainer(tmp_path, model, logs, **kw):
    args = _args(tmp_path / "checkpoints", max_steps=3, lr_scheduler_type="cosine", warmup_steps=1, optim="adamw_torch",
                 learning_rate=1e-3, **kw)
    t = C.make_trainer_class(transformers.Trainer)(
        model=model, args=args, train_dataset=_dataset(12), data_collator=C.Collator(0),
        callbacks=C.make_callbacks(transformers.TrainerCallback, tmp_path, lambda: True, logs.append))
    t.configure_loss("per_part", mean_args=1.0)
    return t


def test_trainer_keeps_the_checkpoint_with_the_highest_accuracy(tmp_path):
    train, dev = _dataset(32), _dataset(6)
    T = C.make_trainer_class(transformers.Trainer)
    args = _args(tmp_path / "checkpoints", eval_strategy="steps", eval_steps=2, save_strategy="steps", save_steps=2,
                 save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="acc_action",
                 greater_is_better=C.select_greater_is_better("acc_action"), per_device_eval_batch_size=2, max_steps=8)
    t = T(model=tiny_model(3), args=args, train_dataset=train, eval_dataset=dev, data_collator=C.Collator(0))
    t.configure_loss("per_part", mean_args=1.0)
    t.train()
    accs = [h["eval_acc_action"] for h in t.state.log_history if "eval_acc_action" in h]
    assert len(accs) == 4 and t.state.best_metric == pytest.approx(max(accs))


def _resume_args(out, **kw):
    base = dict(max_steps=-1, num_train_epochs=4, lr_scheduler_type="cosine", warmup_steps=1, optim="adamw_torch",
                learning_rate=5e-3, save_strategy="epoch", save_total_limit=4)
    return _args(out, **{**base, **kw})


def _run(out, model, cbs_kw=None, resume=None, sampler="random", **kw):
    data = _dataset(12)
    t = C.make_trainer_class(transformers.Trainer)(
        model=model, args=_resume_args(out / "checkpoints", **kw), train_dataset=data, data_collator=C.Collator(0),
        callbacks=C.make_callbacks(transformers.TrainerCallback, out, lambda: True, lambda m: None, **(cbs_kw or {})))
    t.configure_loss("per_part", mean_args=1.0)
    if sampler == "weighted":
        t.row_w, _ = C.row_weights(data, {"call": 0.5, "stop": 0.5}, {"synthetic": 0.3})
    elif sampler == "replay":
        from training_code.sft_sampler import ReplaySampler
        for i, r in enumerate(data):
            r["pool"] = int(i % 3 == 0)
        t.epoch_sampler = ReplaySampler([{"id": r["id"], "source": r["source"], "behaviour": r["behaviour"],
                                          "pool": C.POOLS[r["pool"]]} for r in data], replay_share=0.2, seed=5)
    elif sampler == "stratified":
        from training_code.sft_sampler import StratifiedSampler
        t.epoch_sampler = StratifiedSampler([{"id": r["id"], "source": r["source"], "behaviour": r["behaviour"]} for r in data],
                                            samples_per_epoch=12, seed=5)
    t.train(resume_from_checkpoint=resume)
    return t


def _same_weights(a, b):
    for (n, p1), (_, p2) in zip(a.model.named_parameters(), b.model.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6), n


def test_weighted_sampler_epochs_differ_and_repeat_per_epoch():
    data = _dataset(12)
    w, _ = C.row_weights(data, {"call": 0.5, "stop": 0.5}, {"synthetic": 0.3})
    s = C.EpochWeightedSampler(w, 12, seed=3)
    e0, e1 = list(s), list(s)
    s.set_epoch(1)
    assert e0 == e1 and list(s) != e0
    s.set_epoch(0)
    assert list(s) == e0


def test_trainer_logs_loss_per_pool_and_evaluates_two_dev_sets(tmp_path):
    from training_code.sft_sampler import ReplaySampler
    data = _dataset(16)
    for i, r in enumerate(data):
        r["pool"] = int(i % 2)
    args = _args(tmp_path / "checkpoints", max_steps=4, eval_strategy="steps", eval_steps=2, per_device_eval_batch_size=2)
    t = C.make_trainer_class(transformers.Trainer)(model=tiny_model(1), args=args, train_dataset=data,
                                                   eval_dataset={"old": _dataset(4), "new": _dataset(6)},
                                                   data_collator=C.Collator(0))
    t.configure_loss("per_part", mean_args=1.0)
    t.epoch_sampler = ReplaySampler([{"id": r["id"], "source": r["source"], "behaviour": r["behaviour"],
                                      "pool": C.POOLS[r["pool"]]} for r in data], replay_share=0.5, seed=1)
    t.train()
    lines = [h for h in t.state.log_history if "loss_new" in h]
    assert lines and all("loss_replay" in h and h["loss_new"] > 0 for h in lines)
    one = lines[0]
    assert one["loss"] == pytest.approx((one["loss_new"] + one["loss_replay"]) / 2, abs=2e-3)
    ev = [h for h in t.state.log_history if "eval_old_acc_action" in h]
    assert len(ev) == 2 and any("eval_new_loss_action" in h for h in t.state.log_history)
