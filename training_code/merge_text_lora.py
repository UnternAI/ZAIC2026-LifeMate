import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge(base, adapter, output, shard_bytes=1_500_000_000):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(8)
    base, adapter, output = map(Path, (base, adapter, output))
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    for key in ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias"):
        if cfg.get(key):
            raise ValueError(f"Unsupported LoRA option: {key}")
    if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none":
        raise ValueError("Only standard bias-free LoRA is supported")
    full_cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if full_cfg.get("model_type") != "qwen3_5":
        raise ValueError("Expected a Qwen3.5 multimodal source checkpoint")
    index = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    lora = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    pairs = {}
    for key, a in lora.items():
        if not key.endswith(".lora_A.weight"):
            continue
        target = key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
        bkey = key.replace(".lora_A.weight", ".lora_B.weight")
        if target not in index or bkey not in lora:
            raise ValueError(f"Unmapped adapter: {key}")
        pairs[target] = (a, lora[bkey])
    if not pairs or len(pairs) * 2 != len(lora):
        raise ValueError("Adapter has unhandled tensors")
    tmp = output.with_name(output.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    shards, weights, bucket, count, total, used = [], {}, {}, 0, 0, set()
    manifest = {"base_config_sha256": sha256(base / "config.json"),
                "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
                "adapter_config_sha256": sha256(adapter / "adapter_config.json"),
                "format": "text-only; tied embedding; no vision or MTP", "merged_tensors": []}

    def flush():
        nonlocal bucket
        if not bucket:
            return
        filename = f"model-{len(shards) + 1:05d}.safetensors"
        save_file(bucket, str(tmp / filename), metadata={"format": "pt"})
        weights.update({key: filename for key in bucket})
        shards.append(filename)
        bucket = {}

    with ExitStack() as stack:
        readers = {name: stack.enter_context(safe_open(str(base / name), framework="pt", device="cpu"))
                   for name in set(index.values())}
        for key in sorted(index):
            if not key.startswith("model.language_model."):
                continue
            tensor = readers[index[key]].get_tensor(key)
            if key in pairs:
                a, b = pairs[key]
                if a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0] or a.shape[0] != cfg["r"]:
                    raise ValueError(f"Invalid adapter shape for {key}")
                delta = (b.float() @ a.float()) * (cfg["lora_alpha"] / cfg["r"])
                if delta.shape != tensor.shape or not torch.isfinite(delta).all():
                    raise ValueError(f"Invalid delta for {key}")


                delta = delta.to(a.dtype).to(tensor.dtype)
                tensor = (tensor + delta).contiguous()
                used.add(key)
                manifest["merged_tensors"].append(key)
            name = key.replace("model.language_model.", "model.", 1)
            size = tensor.numel() * tensor.element_size()
            if bucket and sum(t.numel() * t.element_size() for t in bucket.values()) + size > shard_bytes:
                flush()
            bucket[name] = tensor
            count += tensor.numel()
            total += size
        flush()
    if used != set(pairs):
        raise ValueError(f"Adapters not merged into text model: {set(pairs) - used}")
    if count >= 5_000_000_000:
        raise ValueError(f"LLM parameter limit exceeded: {count}")
    text_cfg = {**full_cfg["text_config"], "architectures": ["Qwen3_5ForCausalLM"],
                "max_position_embeddings": 16384, "mtp_num_hidden_layers": 0,
                "tie_word_embeddings": True}
    (tmp / "config.json").write_text(json.dumps(text_cfg, indent=2) + "\n", encoding="utf-8")
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weights}, indent=2) + "\n", encoding="utf-8")
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"):
        source = adapter / filename if (adapter / filename).is_file() else base / filename
        if source.is_file():
            shutil.copy2(source, tmp / filename)
    manifest.update(parameters=count, tensor_count=len(weights), bytes=total,
                    merged_pairs=len(used), shard_sha256={n: sha256(tmp / n) for n in shards})
    (tmp / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.rename(output)
    print(json.dumps({"output": str(output), "parameters": count, "merged_pairs": len(used), "bytes": total}))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    merge(args.base, args.adapter, args.out)


if __name__ == "__main__":
    main()
