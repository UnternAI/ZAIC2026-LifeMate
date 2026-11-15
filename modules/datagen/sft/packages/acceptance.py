from __future__ import annotations

import json
import math
from pathlib import Path
import random

from .manifest import digest, sha256

SLICES = ('old_only', 'new_only', 'mixed', 'ask', 'empty')
STACK = ('initial_checkpoint', 'asr', 'backend', 'recipe', 'replay')


def _artifact(ref: dict, base: Path, blockers: list[str], name: str, *, parse=True):
    try:
        path = base / ref['path']
        if sha256(path) != ref['sha256']:
            raise ValueError('digest drift')
        return json.loads(path.read_text()) if parse else ref['sha256']
    except (OSError, ValueError, TypeError, KeyError):
        blockers.append('artifact_unbound:' + name)
        return None


def evaluate_acceptance(config: dict, pairs: list[dict], base: Path = Path('.')) -> dict:
    blockers, reports = [], {}
    if config.get('schema') != 'old_app_acceptance.v1':
        blockers.append('config_schema')
    if config.get('independent_dev') is not True or config.get('dev_lineage_disjoint') is not True:
        blockers.append('dev_independence_unproven')
    stack = {k: _artifact(config.get('fixed_stack', {}).get(k), base, blockers, k, parse=False) for k in STACK}
    dev = _artifact(config.get('dev_split'), base, blockers, 'dev_split')
    train_lineages = _artifact(config.get('train_lineages'), base, blockers, 'train_lineages')
    if set(config.get('required_slices', [])) != set(SLICES):
        blockers.append('required_slices')
    samples = config.get('bootstrap_samples', 2000)
    if type(samples) is not int or not 100 <= samples <= 100000:
        blockers.append('bootstrap_samples'); samples = 2000
    expected_identity = digest({'stack': stack,
        'dev_split_sha256': (config.get('dev_split') or {}).get('sha256'),
        'train_lineages_sha256': (config.get('train_lineages') or {}).get('sha256')})
    if config.get('experiment_identity') != expected_identity:
        blockers.append('experiment_identity')
    if not pairs:
        blockers.append('paired_results_missing')
    seen, by_slice, metadata = set(), {s: [] for s in SLICES}, {}
    for row in pairs:
        try:
            identity, memberships = row['case_id'], row['slices']
            if (not isinstance(identity, str) or not identity or identity in seen
                    or not isinstance(memberships, list) or not memberships
                    or len(set(memberships)) != len(memberships) or set(memberships) - set(SLICES)):
                raise ValueError('identity or memberships')
            seen.add(identity)
            baseline, candidate = row['baseline'], row['candidate']
            if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in (baseline, candidate)):
                raise ValueError('score')
            metadata[identity] = set(memberships)
            for name in memberships:
                by_slice[name].append(candidate - baseline)
        except (KeyError, TypeError, ValueError):
            blockers.append('invalid_pair')
    if not isinstance(dev, list) or not isinstance(train_lineages, list) or any(not isinstance(x, str) for x in train_lineages):
        blockers.append('dev_lineage_evidence')
    else:
        dev_ids = set()
        for row in dev:
            try:
                identity, lineages = row['case_id'], row['lineage_ids']
                if (identity in dev_ids or row.get('eligible_train_dev') is not True
                        or not isinstance(lineages, list) or not lineages
                        or any(not isinstance(x, str) or not x for x in lineages)
                        or set(lineages) & set(train_lineages)
                        or metadata.get(identity) != set(row['slices'])):
                    raise ValueError('dev proof')
                dev_ids.add(identity)
            except (KeyError, TypeError, ValueError):
                blockers.append('dev_lineage_evidence')
        if dev_ids != seen:
            blockers.append('dev_case_coverage')
    for role in ('baseline', 'candidate'):
        run = _artifact(config.get(role + '_run'), base, blockers, role + '_run')
        try:
            valid = (run['status'] == 'complete' and run['experiment_identity'] == expected_identity
                     and run['stack_sha256'] == digest(stack)
                     and run['dev_split_sha256'] == config['dev_split']['sha256']
                     and run['scores_sha256'] == digest(sorted((p['case_id'], p[role]) for p in pairs)))
        except (KeyError, TypeError):
            valid = False
        if not valid:
            blockers.append('run_binding:' + role)
    rng = random.Random(config.get('seed', 0))
    for name, deltas in by_slice.items():
        minimum = config.get('min_pairs_by_slice', {}).get(name)
        if type(minimum) is not int or minimum < 2 or len(deltas) < minimum:
            blockers.append('undersized_slice:' + name)
            reports[name] = {'pairs': len(deltas), 'minimum_pairs': minimum, 'pass': False}
            continue
        n = len(deltas)
        means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(samples))
        low, high = means[int(.025 * samples)], means[min(samples - 1, int(.975 * samples))]
        if name == 'new_only':
            threshold = config.get('min_new_gain')
            passed = type(threshold) in (int, float) and math.isfinite(threshold) and threshold >= 0 and low > threshold
        else:
            margin = config.get('margins', {}).get(name)
            passed = type(margin) in (int, float) and math.isfinite(margin) and margin >= 0 and low >= -margin
        reports[name] = {'pairs': n, 'minimum_pairs': minimum, 'paired_delta': sum(deltas) / n,
                         'bootstrap_95pct': [low, high], 'pass': passed}
        if not passed:
            blockers.append('slice_acceptance:' + name)
    return {'accepted': not blockers, 'status': 'pass' if not blockers else 'blocked',
            'unique_paired_cases': len(seen), 'slice_memberships': sum(len(v) for v in by_slice.values()),
            'slices': reports, 'blockers': sorted(set(blockers)),
            'training_dispatched': False, 'checkpoint_selected': False}
