import json
from pathlib import Path

import pytest

from training_code import sft_core as C

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[2]
THINK_END = [7, 8]


def row(prompt, completion, **kw):
    return {"id": kw.pop("id", "r"), "segments": [[prompt, 0], [completion, 1]], **kw}


def test_encode_row_weights_and_mask():
    x = C.encode_row(row("ab", "th</think>CALL"), enc, THINK_END, 2.0)
    assert x["labels"][:2] == [-100, -100] and x["loss_weights"][:2] == [0.0, 0.0]
    comp_w = x["loss_weights"][2:]

    assert comp_w == [1.0] * 4 + [2.0] * 4
    assert x["action_mask"][2:] == [0] * 4 + [1] * 4
    assert len(x["input_ids"]) == len(x["labels"]) == len(x["loss_weights"]) == len(x["action_mask"])


def test_encode_row_without_think_end_is_all_action():
    x = C.encode_row(row("ab", "reply"), enc, THINK_END, 3.0)
    assert x["loss_weights"][2:] == [3.0] * 5 and x["action_mask"][2:] == [1] * 5


def test_parse_mapping_from_cli():
    assert C.parse_mapping("call=0.7,stop=0.3") == {"call": 0.7, "stop": 0.3}


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return transformers.LlamaForCausalLM(cfg)


def test_token_nll_chunking_matches_unchunked():
    m = tiny_model()
    b = C.Collator(0)([C.encode_row(row("abcdefgh", "xyz</think>CALLZZ"), enc, THINK_END, 1.0)])
    logits = m(input_ids=b["input_ids"]).logits
    assert torch.allclose(C.token_nll(logits, b["labels"], chunk=3), C.token_nll(logits, b["labels"], chunk=4096))


def _dataset(n, action_weight):
    rows = []
    for i in range(n):
        r = row("u" * (5 + i % 4), "th" * (1 + i % 3) + "</think>" + ("CALL" if i % 3 else "done"),
                id=f"r{i}", behaviour="call" if i % 3 else "stop", source="synthetic" if i % 2 else "real")
        x = C.encode_row(r, enc, THINK_END, action_weight)
        x.update(id=r["id"], behaviour=r["behaviour"], source=r["source"])
        rows.append(x)
    return rows


def _args(out, **kw):
    base = dict(output_dir=str(out), per_device_train_batch_size=1, gradient_accumulation_steps=4, max_steps=6,
                learning_rate=1e-2, lr_scheduler_type="constant", optim="adamw_torch", report_to="none",
                remove_unused_columns=False, use_cpu=True, seed=3, logging_steps=1, save_strategy="no",
                train_sampling_strategy="random", dataloader_num_workers=0)
    base.update(kw)
    return transformers.TrainingArguments(**base)


def batch_enc(texts):
    return [enc(t) for t in texts]
