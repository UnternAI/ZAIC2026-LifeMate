import argparse, json, os, random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--train", required=True); ap.add_argument("--val")
ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rank", type=int, default=32); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--max-len", type=int, default=16384)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.model)


def render(msgs, tools, gen=False):
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen)


def encode(rec):

    msgs, tools, start = rec["messages"], rec["tools"], rec["train_from"]
    full = render(msgs, tools)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    for i in range(start, len(msgs)):
        if msgs[i]["role"] != "assistant":
            continue
        pre = render(msgs[:i], tools, gen=True)
        upto = render(msgs[:i + 1], tools)
        assert full.startswith(upto) and upto.startswith(pre), f"template not prefix-stable at {rec['id']}:{i}"
        a0 = len(tok(pre, add_special_tokens=False)["input_ids"])
        a1 = len(tok(upto, add_special_tokens=False)["input_ids"])
        for j in range(a0, min(a1, len(ids))):
            labels[j] = ids[j]
    return ids[: a.max_len], labels[: a.max_len]


def load(p):
    out, skipped = [], 0
    for l in open(p, encoding="utf-8"):
        if not l.strip():
            continue
        ids, lab = encode(json.loads(l))
        if all(x == -100 for x in lab):
            skipped += 1; continue
        out.append({"input_ids": ids, "labels": lab})
    print(f"{p}: {len(out)} examples, skipped {skipped}, max len {max(len(x['input_ids']) for x in out)}, "
          f"mean len {sum(len(x['input_ids']) for x in out) / len(out):.0f}", flush=True)
    return out


train = load(a.train)
val = load(a.val) if a.val else None


def collate(b):
    m = max(len(x["input_ids"]) for x in b)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return {"input_ids": torch.tensor([x["input_ids"] + [pad] * (m - len(x["input_ids"])) for x in b]),
            "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (m - len(x["input_ids"])) for x in b]),
            "labels": torch.tensor([x["labels"] + [-100] * (m - len(x["labels"])) for x in b])}


model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=a.accum,
                         learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.05, num_train_epochs=a.epochs, bf16=True,
                         logging_steps=10, eval_strategy="epoch" if val else "no", save_strategy="epoch", save_total_limit=1,
                         report_to="none", seed=a.seed, dataloader_num_workers=2, group_by_length=True, remove_unused_columns=False)
tr = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate)
tr.train()
ad = os.path.join(a.out, "adapter"); model.save_pretrained(ad)
merged = model.merge_and_unload()
md = os.path.join(a.out, "merged"); merged.save_pretrained(md, safe_serialization=True); tok.save_pretrained(md)
json.dump(tr.state.log_history, open(os.path.join(a.out, "log.json"), "w"), indent=1)
print("saved", md, flush=True)
