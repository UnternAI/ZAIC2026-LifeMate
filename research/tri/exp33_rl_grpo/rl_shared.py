from __future__ import annotations

import copy


def patch_linear_cache():

    import torch
    import torch.nn.functional as F
    from transformers import cache_utils as cu
    cls = cu.LinearAttentionLayer
    if getattr(cls, "_rl_patched", False):
        return

    def update_conv_state(self, conv_states, state_idx: int = 0, conv_kernel_size=None, **kwargs):
        if not self.is_conv_states_initialized[state_idx]:
            self.lazy_initialization(conv_states=conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size)
        k = self.conv_kernel_size[state_idx]
        if not self.has_previous_state[state_idx]:
            full = conv_states
            self.has_previous_state[state_idx] = True
            if full.shape[-1] < k:
                full = F.pad(full, (k - full.shape[-1], 0), value=0)
        else:
            full = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
        self.conv_states[state_idx] = full[..., -k:]
        return full

    def update_recurrent_state(self, recurrent_states, state_idx: int = 0, **kwargs):
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        self.recurrent_states[state_idx] = recurrent_states
        return recurrent_states

    cls.update_conv_state = update_conv_state
    cls.update_recurrent_state = update_recurrent_state
    cls._rl_patched = True


def _is_linear(layer) -> bool:
    return hasattr(layer, "recurrent_states") and isinstance(getattr(layer, "recurrent_states"), dict)


def cache_spec(cache):

    import torch
    spec, ts = [], []
    for li, layer in enumerate(cache.layers):
        for kind in ("keys", "values"):
            t = getattr(layer, kind, None)
            if torch.is_tensor(t):
                spec.append((li, kind, None))
                ts.append(t)
        if _is_linear(layer):
            for kind in ("conv_states", "recurrent_states"):
                for i, t in getattr(layer, kind).items():
                    if torch.is_tensor(t):
                        spec.append((li, kind, i))
                        ts.append(t)
    return spec, ts


def cache_with(template, spec, tensors):

    new = copy.copy(template)
    new.layers = []
    for layer in template.layers:
        l2 = copy.copy(layer)
        if _is_linear(layer):
            for d in ("conv_states", "recurrent_states", "is_conv_states_initialized", "is_recurrent_states_initialized",
                      "has_previous_state", "conv_kernel_size"):
                setattr(l2, d, dict(getattr(layer, d)))
        new.layers.append(l2)
    for (li, kind, i), t in zip(spec, tensors):
        if i is None:
            setattr(new.layers[li], kind, t)
        else:
            getattr(new.layers[li], kind)[i] = t
    return new


def _chunks(n: int, size: int, min_tail: int = 16):
    b = list(range(0, n, size)) + [n]
    if len(b) > 2 and b[-1] - b[-2] < min_tail:
        b.pop(-2)
    return list(zip(b[:-1], b[1:]))


def lcp_len(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    first = seqs[0]
    for i in range(n):
        t = first[i]
        if any(s[i] != t for s in seqs[1:]):
            return i
    return n


def shared_group_backward(model, new_cache, pieces: list[dict], loss_fn, chunk: int = 2048, min_prefix: int = 256):

    import torch
    out_lp = []

    def logp_of(out, ids):
        logits = out.logits[0, -(len(ids) + 1):-1].float()
        return torch.log_softmax(logits, -1).gather(1, torch.tensor(ids, device=logits.device)[:, None])[:, 0]

    dev = next(model.parameters()).device
    L = lcp_len([p["ctx"] for p in pieces])
    L = min(L, min(len(p["ctx"]) for p in pieces) - 1)
    if L < min_prefix:
        for p in pieces:
            x = torch.tensor([p["ctx"] + p["ids"]], device=dev)
            lp = logp_of(model(input_ids=x, logits_to_keep=len(p["ids"]) + 1), p["ids"])
            loss_fn(lp, p).backward()
            out_lp.append(lp.detach())
        return out_lp, {"prefix": 0, "fallback": True}

    prefix = pieces[0]["ctx"][:L]
    spans = _chunks(L, chunk)

    cache = new_cache()
    snaps = []
    with torch.no_grad():
        for a, b in spans:
            spec, ts = cache_spec(cache)
            snaps.append((cache_with(cache, spec, ts) if spec else None, spec, [t.detach().clone() for t in ts]))
            model(input_ids=torch.tensor([prefix[a:b]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
    spec_f, ts_f = cache_spec(cache)
    leaves = [t.detach().clone().requires_grad_(True) for t in ts_f]

    for p in pieces:
        c = cache_with(cache, spec_f, leaves)
        tail = p["ctx"][L:] + p["ids"]
        out = model(input_ids=torch.tensor([tail], device=dev), past_key_values=c, use_cache=True,
                    logits_to_keep=len(p["ids"]) + 1)
        lp = logp_of(out, p["ids"])
        loss_fn(lp, p).backward()
        out_lp.append(lp.detach())
    grads = {s: (t.grad if t.grad is not None else None) for s, t in zip(spec_f, leaves)}

    for (a, b), (tmpl, spec_k, ts_k) in zip(reversed(spans), reversed(snaps)):
        leaves_k = [t.clone().requires_grad_(True) for t in ts_k]
        c = cache_with(tmpl, spec_k, leaves_k) if spec_k else new_cache()
        model(input_ids=torch.tensor([prefix[a:b]], device=dev), past_key_values=c, use_cache=True, logits_to_keep=1)
        spec_o, ts_o = cache_spec(c)
        outs, gs = [], []
        for s, t in zip(spec_o, ts_o):
            g = grads.get(s)
            if g is not None and t.requires_grad:
                outs.append(t)
                gs.append(g)
        if outs:
            torch.autograd.backward(outs, gs)
        grads = {s: t.grad for s, t in zip(spec_k, leaves_k)}
    return out_lp, {"prefix": L, "chunks": len(spans), "fallback": False}
