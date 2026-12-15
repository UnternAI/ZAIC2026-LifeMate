# Run LifeMate

[Overview](../README.md) · [Model guide](models/README.md) · [Training and merge](../training_code/README.md)

## Prepare the weights


```bash
git clone https://github.com/UnternAI/ZAIC2026-LifeMate.git
cd ZAIC2026-LifeMate
python -m pip install huggingface_hub torch safetensors
python scripts/fetch_weights.py
```

The helper downloads the [two ASR models](models/README.md), the [final t_3m LoRA](https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA) and the [Qwen3.5-4B base](https://huggingface.co/unsloth/Qwen3.5-4B) at pinned revisions. Downloads use anonymous HTTPS. To opt into Xet, set `HF_HUB_DISABLE_XET=0` before starting the helper. The helper verifies the 18 [speech files](../scripts/asr_weights.json) and the [language model inputs](../scripts/merge_t3m.py) by SHA-256. It never downloads competition data.

- For speech only, run `python scripts/fetch_weights.py --asr-only`.
- For the language model only, run `python scripts/merge_t3m.py`.
- To reuse a local adapter, pass `--adapter /path/to/soup_t3m`. The adapter SHA-256 starts with `a9f8050a`.

The merge runs on CPU. Existing ASR folders are verified and reused. Allow about 25 GB for the model cache and installed weights, plus room for Docker. The helper checks all 16 merged files before installing the text model. If an existing folder fails verification, move it aside before retrying. To use local files for the language model, run `python scripts/merge_t3m.py --base /path/to/base --adapter /path/to/soup_t3m`. Complete the downloads before enabling offline mode.

### Direct download if the Hub client stalls

Use HTTPS to fetch just the two adapter files. The same SHA-256 checks apply before the merge. The base model and ASR checkpoints still come from the Hub unless supplied locally.

```bash
adapter_dir="$(mktemp -d)"
url="https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA/resolve/863672bd60a462cfabfab7c61c1509130d45e18b"
for file in adapter_config.json adapter_model.safetensors; do
  curl --fail --location --retry 3 "$url/$file" --output "$adapter_dir/$file" || break
done
python scripts/fetch_weights.py --adapter "$adapter_dir"
```


## Offline inference

The reference environment uses Linux x86-64, Docker with NVIDIA GPU support, a CUDA 13 compatible driver and one GPU with 32 GB of memory. Build after the download. Allow additional disk space for Docker layers.

The input directory must be a **trusted, authorised split** with its own catalogue, runtime tools, audio and input records. The supplied tools run Python code. Keep the directory outside this checkout. Never submit these files or raw output to GitHub.

```bash
docker build --platform linux/amd64 -t lifemate:t3m .
export SPLIT_DIR=/absolute/path/to/authorised/split
mkdir -p outputs
docker run --rm --gpus all --network none -e LIMIT=1 \
  --mount "type=bind,src=$SPLIT_DIR,dst=/data,readonly" \
  --mount "type=bind,src=$PWD/outputs,dst=/result" lifemate:t3m
```

Remove `-e LIMIT=1` for a complete split. Inspect the submission and timing report locally. Do not attach them to a public bug report. A failed validation or a run with an agent error needs investigation even if a file was written.

The [Dockerfile](../Dockerfile) sets the inference flags. The [build allowlist](../.dockerignore) includes only runtime source, dependency pins and the expected model files.
