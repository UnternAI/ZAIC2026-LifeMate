import argparse, json, os, sys, random
import numpy as np
import soundfile as sf
import torch
from transformers import (WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments)
import jiwer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textnorm import norm

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=float, default=5); ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val-limit", type=int, default=0)
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

proc = WhisperProcessor.from_pretrained(a.model, language="vietnamese", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32)
model.config.apply_spec_augment = True
model.config.mask_time_prob = 0.05
model.config.mask_feature_prob = 0.05
model.config.forced_decoder_ids = None
model.generation_config.language = "vi"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model.config.use_cache = False


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


class DS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x, sr = sf.read(r["audio"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        feats = proc.feature_extractor(x, sampling_rate=sr).input_features[0]
        labels = proc.tokenizer(r["text"]).input_ids
        return {"input_features": feats, "labels": labels}


def collate(batch):
    feats = proc.feature_extractor.pad([{"input_features": b["input_features"]} for b in batch], return_tensors="pt")
    lab = proc.tokenizer.pad([{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
    labels = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
    if (labels[:, 0] == model.config.decoder_start_token_id).all():
        labels = labels[:, 1:]
    return {"input_features": feats["input_features"], "labels": labels}


train_rows, val_rows = read(a.train), read(a.val)
if a.val_limit:
    val_rows = val_rows[: a.val_limit]


def metrics(pred):
    ids = pred.predictions
    ids = np.where(ids != -100, ids, proc.tokenizer.pad_token_id)
    lab = np.where(pred.label_ids != -100, pred.label_ids, proc.tokenizer.pad_token_id)
    raw_h = proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
    raw_r = proc.tokenizer.batch_decode(lab, skip_special_tokens=True)
    H = [norm(t) for t in raw_h]
    R = [norm(t) or "trống" for t in raw_r]
    with open(os.path.join(a.out, "eval_samples.txt"), "a", encoding="utf-8") as f:
        f.write("=== eval\n")
        for r, h, hid in list(zip(raw_r, raw_h, ids))[:12]:
            f.write(f"R: {r}\nH: {h}\nT: {proc.tokenizer.decode(hid[:8], skip_special_tokens=False)}\n\n")
    return {"wer": 100 * jiwer.wer(R, H), "cer": 100 * jiwer.cer(R, H)}


args = Seq2SeqTrainingArguments(
    output_dir=a.out, per_device_train_batch_size=a.bs, per_device_eval_batch_size=16, gradient_accumulation_steps=a.accum,
    learning_rate=a.lr, warmup_ratio=0.1, lr_scheduler_type="linear", num_train_epochs=a.epochs, weight_decay=0.01,
    bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_bnb_8bit", eval_strategy="epoch", save_strategy="epoch",
    save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
    predict_with_generate=True, generation_max_length=160, generation_num_beams=1, logging_steps=25,
    dataloader_num_workers=6, report_to="none", seed=a.seed, remove_unused_columns=False, save_only_model=True)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=DS(train_rows), eval_dataset=DS(val_rows),
                         data_collator=collate, compute_metrics=metrics, processing_class=proc.feature_extractor)
print("zero-shot eval:", trainer.evaluate(), flush=True)
trainer.train()
best = os.path.join(a.out, "best")
trainer.save_model(best); proc.save_pretrained(best)
print("final eval:", trainer.evaluate(), flush=True)
json.dump({"best": trainer.state.best_model_checkpoint, "log": trainer.state.log_history}, open(os.path.join(a.out, "trainer_log.json"), "w"), indent=1)
