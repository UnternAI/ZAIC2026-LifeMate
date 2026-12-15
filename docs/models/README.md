# LifeMate model guide

[Run the pipeline](../RUN.md#prepare-the-weights) · [How Fusion-in-Thought works](../ARCHITECTURE.md) · [Training and merge](../../training_code/README.md)

The two speech models listen to the same request. The agent reads one transcript when the words agree and both transcripts when they differ.

[![Gipformer v3, CPU speech recognition](gipformer.png)](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026)

### Gipformer v3 · Vietnamese speech

The ONNX transducer runs on CPU. Its decoder can use names and places from conversation context as hotwords. [Download the checkpoint and try a WAV file](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026).

[![Whisper large-v3-turbo, second transcript](whisper.png)](https://huggingface.co/UnternAI/whisper-large-v3-turbo-LifeMate)

### Whisper large-v3-turbo · Mixed-language speech

Whisper provides a second reading of English terms and names in Vietnamese speech. The runtime decodes in FP32. [Download the Transformers checkpoint](https://huggingface.co/UnternAI/whisper-large-v3-turbo-LifeMate).

[![Fusion-in-Thought, final t_3m LoRA](t3m.png)](https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA)

### Fusion-in-Thought · Tool use

The agent checks transcripts against the conversation and the tools available on the phone. The final LoRA combines R0, E4 and R1m in a 40/40/20 split. [Download the combined LoRA](https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA) or [merge it into Qwen3.5-4B](../RUN.md#prepare-the-weights) to produce the text-only checkpoint used for inference.

## Download and verify

```bash
python -m pip install huggingface_hub torch safetensors
python scripts/fetch_weights.py
```

Run `python scripts/fetch_weights.py --asr-only` again from the repository root to check both speech checkpoints. The [pinned revisions and checksums](../../scripts/asr_weights.json) cover the exact files installed under `weights/`. Keep any licensed inputs outside Git and supply them locally at runtime.
