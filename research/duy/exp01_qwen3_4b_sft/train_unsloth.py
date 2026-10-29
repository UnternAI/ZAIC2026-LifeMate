from unsloth import FastLanguageModel

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fmt import render, uses_think


def encode(tok, msgs, n_prompt, think, max_len):
    ids, labels = [], []
    for text, train in render(msgs, n_prompt, think):
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if train else [-100] * len(t)
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


if __name__ == "__main__":
    main()
