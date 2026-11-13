from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

STEP_FIRST, STEP_LATER = "first", "later"


def _largest_remainder(total: int, shares: dict) -> dict:
    """Integers proportional to ``shares`` that sum exactly to ``total`` (Hamilton method, ties broken by key)."""
    s = sum(shares.values())
    if total <= 0 or s <= 0:
        return {k: 0 for k in shares}
    raw = {k: total * v / s for k, v in shares.items()}
    out = {k: int(math.floor(x)) for k, x in raw.items()}
    rest = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (out[k] - raw[k], str(k)))[:rest]:
        out[k] += 1
    return out


def _water_fill(natural: dict, caps: dict) -> dict:
    """Shares close to ``natural`` (sum 1) with share[k] <= caps[k]; the mass removed from capped keys goes to the
    uncapped ones in proportion to their natural share."""
    shares, fixed = dict(natural), {}
    while True:
        over = {k for k, v in shares.items() if k not in fixed and k in caps and v > caps[k] + 1e-12}
        if not over:
            return shares
        for k in over:
            fixed[k] = caps[k]
        free = {k: natural[k] for k in shares if k not in fixed}
        left = 1.0 - sum(fixed.values())
        if left < -1e-9 or (left > 1e-9 and sum(free.values()) <= 0):
            raise ValueError(f"source_max_share {caps} cannot hold with the sources present {sorted(natural)}")
        z = sum(free.values())
        shares = {**fixed, **{k: (left * v / z if z else 0.0) for k, v in free.items()}}


def plan_strata(meta, *, behaviour_target=None, source_share=None, source_max_share=None, source_groups=None,
                by_step=True, samples_per_epoch=None, max_repeat=2.0, strict=False):
    """Rows per stratum and how many to draw per epoch. Returns (plan, report).

    plan:   {stratum: {"rows": int array, "choose": int}}; stratum = (source group, behaviour[, step])
    report: shares, epoch size, shortfalls, expected repeats."""
    if max_repeat < 1:
        raise ValueError("max_repeat must be >= 1 (1 = never repeat a row within an epoch)")
    groups = source_groups or {}
    cells = defaultdict(list)
    for i, m in enumerate(meta):
        key = (groups.get(m.get("source", "unknown"), m.get("source", "unknown")), m["behaviour"])
        if by_step:
            key += (STEP_FIRST if m.get("step", 0) == 0 else STEP_LATER,)
        cells[key].append(i)
    n = len(meta)
    if n == 0:
        raise ValueError("no rows")
    src_n = Counter()
    for k, rows in cells.items():
        src_n[k[0]] += len(rows)
    natural = {s: c / n for s, c in src_n.items()}

    if source_share:
        missing = [s for s, v in source_share.items() if v > 0 and s not in src_n]
        if missing:
            raise ValueError(f"source_share names sources with no rows: {missing}")
        unlisted = sorted(s for s in src_n if s not in source_share)
        if unlisted:
            raise ValueError(f"sources present but missing from source_share: {unlisted}")
        z = sum(source_share[s] for s in src_n)
        shares = {s: source_share[s] / z for s in src_n}
    else:
        shares = _water_fill(natural, {s: v for s, v in (source_max_share or {}).items() if s in src_n})

    cell_share = {}
    for s in src_n:
        mine = {k: rows for k, rows in cells.items() if k[0] == s}
        beh_n = Counter()
        for k, rows in mine.items():
            beh_n[k[1]] += len(rows)
        if behaviour_target:
            unknown = sorted(b for b in beh_n if b not in behaviour_target)
            if unknown:
                raise ValueError(f"behaviour_target has no share for {unknown}")
            z = sum(behaviour_target[b] for b in beh_n)
            beh_share = {b: behaviour_target[b] / z if z else 0.0 for b in beh_n}
        else:
            beh_share = {b: c / src_n[s] for b, c in beh_n.items()}
        for k, rows in mine.items():
            cell_share[k] = shares[s] * beh_share[k[1]] * len(rows) / beh_n[k[1]]

    total = int(samples_per_epoch) if samples_per_epoch else n
    choose = _largest_remainder(total, cell_share)
    cap = {k: int(math.floor(len(cells[k]) * max_repeat)) for k in cells}
    shortfall = {}
    for _ in range(len(cells) + 1):
        over = {k: choose[k] - cap[k] for k in cells if choose[k] > cap[k]}
        if not over:
            break
        for k, extra in over.items():
            choose[k] = cap[k]
            for pool in ([j for j in cells if j[0] == k[0] and j != k], [j for j in cells if j[0] != k[0]]):
                while extra > 0:
                    room = {j: cap[j] - choose[j] for j in pool if cap[j] > choose[j] and cell_share[j] > 0}
                    if not room:
                        break
                    give = _largest_remainder(min(extra, sum(room.values())), {j: cell_share[j] for j in room})
                    moved = 0
                    for j, g in give.items():
                        g = min(g, room[j])
                        choose[j] += g
                        moved += g
                    extra -= moved
                    if moved == 0:
                        break
            if extra:
                shortfall[k] = shortfall.get(k, 0) + extra
    deficit = {k: round(cell_share[k] * total) - choose[k] for k in cells if round(cell_share[k] * total) > choose[k]}
    if deficit and strict:
        raise ValueError(f"strata below their quota with max_repeat {max_repeat}: {deficit}")
    if sum(choose.values()) != total:
        raise ValueError(f"cannot draw {total} rows per epoch with max_repeat {max_repeat}; at most "
                         f"{sum(cap.values())} (raise max_repeat or lower samples_per_epoch)")
    plan = {k: {"rows": np.asarray(cells[k], dtype=np.int64), "choose": choose[k]} for k in sorted(cells, key=str)}
    got_src, got_beh = Counter(), Counter()
    for k, p in plan.items():
        got_src[k[0]] += p["choose"]
        got_beh[k[1]] += p["choose"]
    report = {
        "rows": n, "samples_per_epoch": total,
        "source_share_natural": {s: round(v, 4) for s, v in sorted(natural.items())},
        "source_share_planned": {s: round(got_src[s] / total, 4) for s in sorted(got_src)},
        "behaviour_planned": {b: round(c / total, 4) for b, c in sorted(got_beh.items())},
        "below_quota": {"/".join(k): v for k, v in deficit.items()},
        "max_repeat_per_row": round(max((p["choose"] / len(p["rows"]) for p in plan.values()), default=0), 3),
        "rows_never_drawn_per_epoch": int(sum(max(0, len(p["rows"]) - p["choose"]) for p in plan.values())),
    }
    return plan, report


def interleave(counts: dict, rng=None) -> list:
    """Megatron-style blend: position t takes the stratum whose count is furthest below share * t (ties random)."""
    keys = [k for k, c in counts.items() if c > 0]
    c = np.array([counts[k] for k in keys], dtype=np.float64)
    total = int(c.sum())
    w = c / max(1.0, c.sum())
    used = np.zeros(len(keys))
    jitter = (rng.random(len(keys)) * 1e-9) if rng is not None else np.zeros(len(keys))
    out = []
    for t in range(total):
        err = w * max(t, 1) - used + jitter
        err[used >= c] = -np.inf
        j = int(np.argmax(err))
        out.append(keys[j])
        used[j] += 1
    return out


class StratifiedSampler:


    def __init__(self, meta, *, behaviour_target=None, source_share=None, source_max_share=None, source_groups=None,
                 by_step=True, samples_per_epoch=None, max_repeat=2.0, group_cap=None, seed=3407, strict=False):
        self.meta = meta
        self.plan, self.report = plan_strata(
            meta, behaviour_target=behaviour_target, source_share=source_share, source_max_share=source_max_share,
            source_groups=source_groups, by_step=by_step, samples_per_epoch=samples_per_epoch,
            max_repeat=max_repeat, strict=strict)
        self.group_cap, self.seed = group_cap, seed
        self.groups = [m.get("repeat_key") or f"{m.get('id')}#{m.get('step', 0)}" for m in meta]
        self.epoch, self._explicit = 0, False
        self.last_stats = {}

    def __len__(self):
        return self.report["samples_per_epoch"]

    def set_epoch(self, epoch: int):
        self.epoch, self._explicit = int(epoch), True

    def epoch_indices(self, epoch: int) -> list:
        rng = np.random.default_rng([self.seed, epoch])
        used, relaxed, picks = Counter(), 0, {}
        for key, p in self.plan.items():
            rows, k = p["rows"], p["choose"]
            got = []
            while len(got) < k:
                order = rows[rng.permutation(len(rows))]
                took = 0
                for r in order:
                    if len(got) == k:
                        break
                    g = self.groups[r]
                    if self.group_cap and used[g] >= self.group_cap:
                        continue
                    got.append(int(r)); used[g] += 1; took += 1
                if took == 0:
                    for r in rows[rng.permutation(len(rows))][: k - len(got)]:
                        got.append(int(r)); used[self.groups[r]] += 1; relaxed += 1
            picks[key] = got
        out, pos = [], {k: 0 for k in picks}
        for key in interleave({k: len(v) for k, v in picks.items()}, rng):
            out.append(picks[key][pos[key]]); pos[key] += 1
        per_group = Counter(self.groups[i] for i in out)
        self.last_stats = {"epoch": epoch, "rows": len(out), "distinct_rows": len(set(out)),
                           "max_per_group": max(per_group.values(), default=0), "group_cap_relaxed": relaxed}
        return out

    def __iter__(self):
        idx = self.epoch_indices(self.epoch)
        if not self._explicit:
            self.epoch += 1
        return iter(idx)
