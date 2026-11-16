from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

UNSUPPORTED = ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_member(path: Path) -> dict:
    from safetensors.torch import load_file
    cfg = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    for key in UNSUPPORTED:
        if cfg.get(key):
            raise ValueError(f"{path}: unsupported LoRA option {key}")
    if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none":
        raise ValueError(f"{path}: only standard bias-free LoRA is supported")
    mods: dict[str, dict] = {}
    for k, v in load_file(str(path / "adapter_model.safetensors"), device="cpu").items():
        m = re.match(r"(.+)\.lora_([AB])\.weight$", k)
        if not m:
            raise ValueError(f"{path}: unexpected tensor {k}")
        mods.setdefault(m.group(1), {})[m.group(2)] = v.float()
    if any(set(ab) != {"A", "B"} for ab in mods.values()):
        raise ValueError(f"{path}: a module lacks A or B")
    return {"cfg": cfg, "r": int(cfg["r"]), "scale": float(cfg["lora_alpha"]) / int(cfg["r"]), "mods": mods,
            "sha256": sha256(path / "adapter_model.safetensors")}


def soup(members: dict, weights: dict) -> tuple[dict, int]:
    import torch
    names = list(members)
    if set(weights) != set(names):
        raise ValueError(f"weights {sorted(weights)} must name exactly the members {sorted(names)}")
    mods = set(members[names[0]]["mods"])
    for n in names[1:]:
        if set(members[n]["mods"]) != mods:
            raise ValueError(f"member {n} targets other modules than {names[0]}")
    out = {}
    for m in sorted(mods):
        B = torch.cat([members[n]["mods"][m]["B"] * (members[n]["scale"] * weights[n]) for n in names], 1)
        A = torch.cat([members[n]["mods"][m]["A"] for n in names], 0)
        out[m] = (B.contiguous(), A.contiguous())
    return out, sum(members[n]["r"] for n in names)


def write(out_dir: Path, members: dict, weights: dict, tensors: dict, rank: int) -> dict:
    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=False)
    sd = {}
    for m, (B, A) in tensors.items():
        sd[f"{m}.lora_A.weight"] = A
        sd[f"{m}.lora_B.weight"] = B
    save_file(sd, str(out_dir / "adapter_model.safetensors"))
    cfg = dict(members[next(iter(members))]["cfg"])
    cfg.update(r=rank, lora_alpha=rank)
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    meta = {"method": "linear", "weights": weights, "rank": rank, "params": sum(t.numel() for t in sd.values()),
            "members": {n: {"sha256": v["sha256"], "r": v["r"], "scale": v["scale"]} for n, v in members.items()},
            "out_sha256": sha256(out_dir / "adapter_model.safetensors")}
    (out_dir / "SOUP.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", action="append", required=True, help="name=adapter_dir (repeat)")
    ap.add_argument("--weights", required=True, help="name=w,... for every member")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    members = {}
    for spec in a.member:
        name, _, path = spec.partition("=")
        members[name] = load_member(Path(path))
    weights = {k.strip(): float(v) for k, v in (p.split("=") for p in a.weights.split(",") if p.strip())}
    tensors, rank = soup(members, weights)
    meta = write(a.out, members, weights, tensors, rank)
    print(json.dumps({k: meta[k] for k in ("weights", "rank", "params", "out_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
