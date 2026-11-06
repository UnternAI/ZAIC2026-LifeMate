from __future__ import annotations

from dataclasses import dataclass


def group_advantages(rewards: dict[str, list[float]], eps: float = 1e-9) -> dict[str, list[float]]:

    out = {}
    for k, rs in rewards.items():
        if not rs:
            continue
        m = sum(rs) / len(rs)
        if max(rs) - min(rs) <= eps:
            continue
        out[k] = [r - m for r in rs]
    return out


@dataclass
class LossCfg:
    eps_low: float = 0.2
    eps_high: float = 0.28
    delta: float = 0.5


def token_loss(logp_new, logp_old, adv, mask, cfg: LossCfg = LossCfg(), n_norm: float | None = None):

    import torch
    mask = mask.to(logp_new.dtype)
    diff = (logp_new.detach() - logp_old).abs()
    keep = mask * (diff <= cfg.delta).to(mask.dtype)
    ratio = torch.exp(logp_new - logp_old)
    a = adv.unsqueeze(1).to(logp_new.dtype)
    clipped = torch.clamp(ratio, 1 - cfg.eps_low, 1 + cfg.eps_high)
    per_tok = -torch.minimum(ratio * a, clipped * a)
    n_tok = mask.sum().clamp_min(1.0)
    loss = (per_tok * keep).sum() / (n_norm if n_norm else n_tok)
    with torch.no_grad():
        is_clip = ((ratio < 1 - cfg.eps_low) | (ratio > 1 + cfg.eps_high)).to(mask.dtype) * keep
        stats = {"n_tok": float(mask.sum()), "dppo_mask_frac": float(((mask - keep).sum() / n_tok)),
                 "clip_frac": float(is_clip.sum() / keep.sum().clamp_min(1.0)),
                 "mean_abs_dlogp": float((diff * mask).sum() / n_tok)}
    return loss, stats
