# Training and merging the text model

[Overview](../README.md) · [Model downloads](../docs/models/README.md) · [Runtime](../docs/RUN.md)

### Rebuild the final model

Run from the repository root after installing PyTorch, safetensors and huggingface_hub.

```bash
python scripts/merge_t3m.py
```

The [release configuration](../configs/submission/lifemate.yaml) pins the base and adapter. The helper checks both inputs, merges the language layers and verifies 16 output files. The final checkpoint contains 4,205,751,296 parameters. To use existing local snapshots, supply `--base PATH --adapter PATH`.

### What went into the adapter

| Run | Emphasis | Weight |
|---|---|---:|
| R0 | Longer reasoning for difficult decisions | 0.40 |
| E4 | Compact reasoning grounded in speech | 0.40 |
| R1m | Generalisation to new tools with replay | 0.20 |

Each run produced a rank-32 LoRA over 248 layers. For each layer, [soup_lora.py](soup_lora.py) stacks the A factors vertically and concatenates the scaled B factors horizontally. This preserves the sum of weighted updates. Averaging A and B separately would introduce cross terms.

The combined adapter is already public. If you trained three compatible adapters of your own, you can apply the same method.

```bash
python -m training_code.soup_lora \
  --member r0=/path/to/r0 --member e4=/path/to/e4 --member r1m=/path/to/r1m \
  --weights r0=0.4,e4=0.4,r1m=0.2 --out outputs/custom-lora
python training_code/merge_text_lora.py --base /path/to/base \
  --adapter outputs/custom-lora --out outputs/custom-model
```

### Train on your own data

The [trainer](train_unsloth.py), [loss implementation](sft_core.py) and [samplers](sft_sampler.py) are provided for independently prepared inputs. Use a separate training environment. The [example configuration](../configs/train/sft_aod2.yaml) is one SFT profile. The original examples, splits and teacher traces are excluded, so this code alone cannot reproduce training from scratch.

```bash
python -m pip install -r training_code/requirements-train.txt
python -m training_code.train_unsloth --help
```

An example cloud request is **one node with 4 × NVIDIA B300** and a compatible compute image. With four workers and one row per worker, two accumulation steps give eight rows per optimiser update. Inference uses one GPU.
