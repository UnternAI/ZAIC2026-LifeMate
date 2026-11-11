from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

from modules.asr.evaluation.cohort import (assert_disjoint, guarded_path, read_ids,
                                          read_train, sha256_file, validate_ids)
from modules.asr.user_speech import build, coverage_ok, render
from modules.asr.textnorm import norm
from scripts.asr_hotword_pilot import edits

REPO_ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def read_json(path):

    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError('Duplicate JSON key')
            out[key] = value
        return out
    return json.loads(guarded_path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def visible_sample(row):

    context = row['context']
    if isinstance(context, str):
        import ast
        try:
            context = json.loads(context)
        except json.JSONDecodeError:
            context = ast.literal_eval(context)
    if not isinstance(context, dict):
        raise ValueError('context must be a mapping')
    result = dict(id=row['id'], audio=row['audio'], context=deepcopy(context), history=[])
    for turn in row.get('history', []):
        if turn.get('role') == 'user':
            result['history'].append(dict(role='user', audio=turn['audio']))
        elif turn.get('role') == 'assistant':
            result['history'].append({key: deepcopy(turn[key]) for key in
                ('role', 'text', 'tool_calls', 'tool_results') if key in turn})
        else:
            raise ValueError('Unsupported history role')
    return result


def audio_turns(sample):
    turns = [(turn['audio'], 'history') for turn in sample['history'] if turn['role'] == 'user']
    turns.append((sample['audio'], 'final'))
    for audio, _ in turns:
        path = guarded_path(audio)

        if not isinstance(audio, str) or Path(audio).is_absolute() or '\\' in audio or '..' in Path(audio).parts:
            raise ValueError('Invalid audio key')
        if not audio.startswith('audio/') or not path:
            raise ValueError('Expected split-relative audio key')
    if len({audio for audio, _ in turns}) != len(turns):
        raise ValueError('Duplicate audio within session')
    return turns


def paired(baseline, candidate, *, lower=False):
    shared = set(baseline) & set(candidate)
    return dict(paired=len(shared), improved=sum((candidate[k] < baseline[k] if lower else candidate[k] > baseline[k]) for k in shared),
        worsened=sum((candidate[k] > baseline[k] if lower else candidate[k] < baseline[k]) for k in shared),
        unchanged=sum(candidate[k] == baseline[k] for k in shared), unpaired=len(set(baseline) | set(candidate)) - len(shared))


def input_identity(prepared, config, model_receipt):
    return digest(dict(sample=prepared['sample'], speech_blocks=prepared['blocks'], config=config,
                       model_receipt=model_receipt))


class AgentRunner:


    def assert_identity(self):
        from modules.asr.evaluation.model_identity import assert_live_model_binding
        assert_live_model_binding(self.model_receipt['measured_live_identity'], session=self.live_session)

    def __call__(self, prepared):
        from common.env import new_env
        self.assert_identity()
        sample, blocks = prepared['sample'], prepared['blocks']
        self.agent.transcriber = lambda item: deepcopy(blocks) if item['id'] == sample['id'] else {}
        self.agent.episodes.clear()
        started = time.perf_counter()
        env = new_env('train', sample['id'])
        try:
            self.agent.run(sample, env)
            self.assert_identity()
            if len(self.agent.episodes) != 1 or self.agent.episodes[0].error:
                raise RuntimeError(self.agent.episodes[0].error if self.agent.episodes else 'No agent episode')
            return dict(status='complete', id=sample['id'], tool_calls=env.get_tool_calls(),
                state_hash=env.get_state_hash(), agent_elapsed_s=time.perf_counter()-started,
                max_prompt_tokens_observed=max([self.agent.episodes[0].prompt_tokens] +
                    [r['prompt_tokens'] for r in self.agent.episodes[0].trace_rounds]),
                trace=self.agent.episodes[0].trace_rounds)
        except Exception as exc:
            return dict(status='failed', id=sample['id'], error=repr(exc),
                agent_elapsed_s=time.perf_counter()-started, partial_tool_calls=env.get_tool_calls(),
                trace=self.agent.episodes[0].trace_rounds if self.agent.episodes else [])


def execute(prepared, runner, *, emit=lambda variant, record: None, reuse=True, repeat_control=True):

    results = {v: {} for v in VARIANTS}
    def identity_block(item):
        try:
            if hasattr(runner, 'assert_identity'):
                runner.assert_identity()
        except Exception as exc:
            return dict(id=item['sample']['id'], status='blocked', stage='model_identity',
                        error=repr(exc), agent_elapsed_s=None, reused=False)
        return None
    def observe(item):
        blocked = identity_block(item)
        if blocked is not None:
            return blocked
        try:
            return runner(item)
        except Exception as exc:

            return dict(id=item['sample']['id'], status='failed', error=repr(exc), agent_elapsed_s=None)
    baseline = results['legacy']
    for sid, item in prepared['legacy'].items():
        identity = input_identity(item, runner.config, runner.model_receipt)
        record = observe(item)
        record.update(input_identity=identity, reused=False)
        baseline[sid] = record
        emit('legacy', record)
    control = dict(status='not_requested', reuse_enabled=False)
    if reuse and repeat_control:
        sid = next((sid for sid, r in baseline.items() if r['status'] == 'complete'), None)
        if sid is not None:
            repeat = observe(prepared['legacy'][sid])
            emit('deterministic_control', dict(repeat, reused=False))
            fields = ('tool_calls', 'state_hash')
            parity = repeat['status'] == 'complete' and all(repeat.get(k) == baseline[sid].get(k) for k in fields)
            control = dict(status='passed' if parity else 'failed', reuse_enabled=parity,
                           scope='one repeated baseline sample; call/state parity')
        else:
            control = dict(status='blocked_no_completed_baseline', reuse_enabled=False)
    for variant in VARIANTS[1:]:
        for sid, item in prepared[variant].items():
            identity = input_identity(item, runner.config, runner.model_receipt)
            source = baseline[sid]
            blocked = identity_block(item)
            if blocked is not None:
                record = blocked
            elif control['reuse_enabled'] and source['status'] == 'complete' and identity == source['input_identity']:
                record = {k: deepcopy(source[k]) for k in ('id', 'status', 'tool_calls', 'state_hash', 'max_prompt_tokens_observed') if k in source}
                record.update(reused=True, source_variant='legacy', source_input_identity=source['input_identity'],
                    source_model_receipt_sha256=digest(runner.model_receipt), agent_elapsed_s=None)
            else:
                record = observe(item)
                record['reused'] = False
            record['input_identity'] = identity
            results[variant][sid] = record
            emit(variant, record)
    return results, control


def run(args):

    for name in ('items', 'cohort', 'cached_detail', 'asr_dir', 'model_train_ids', 'holdout',
                 'old_pilot_ids', 'decode_ids', 'selected_ids', 'tokenizer', 'model_receipt', 'out'):
        if getattr(args, name, None) is not None:
            guarded_path(getattr(args, name), train_items=name == 'items')
    out = guarded_path(args.out)
    if not out.is_relative_to((REPO_ROOT / 'outputs').resolve()) or out.exists():
        raise ValueError('Use a new directory beneath ignored repo outputs/')
    rows, prepared, asr_summary, receipts = load_frozen(args)
    no_reuse = getattr(args, 'no_reuse', False)
    report = dict(schema_version=1, status='prepared', diagnostic_only=True, promotion_allowed=False,
        scope='current Gip changes only; history main and all raw Whisper fixed', planned_sessions=len(rows),
        reuse_policy=dict(enabled=not no_reuse,
            mode='disabled_all_variants_actual_inference' if no_reuse else 'identical_input_after_passed_control',
            interpretation='Paired agent deltas may include inference variability; reuse is explicitly disabled'
                if no_reuse else 'Reuse requires identical inputs/model/config and a passed repeated control'),
        source_sha256=receipts, asr=asr_summary,
        unresolved=['Gip inherited TTS ancestry unknown', 'cached history/Whisper checkpoint lineage unknown',
                    'exact SFT app membership unknown', 'local HTTP runtime differs from target Docker',
                    'full end-to-end latency not measured'], agent={'status': 'not_requested'})
    out.mkdir(parents=True, exist_ok=False)
    if args.run_agent:
        try:
            if not args.tokenizer or not args.model_receipt:
                raise ValueError('--run-agent requires --tokenizer and --model-receipt')
            runner = AgentRunner(args)
        except Exception as exc:
            report['status'] = 'blocked'
            report['agent'] = dict(status='blocked', error=repr(exc), planned_per_variant=len(rows),
                blocked_per_variant=len(rows), completed=0, score_percent=None)
        else:
            report['agent_config'] = runner.config
            report['model_identity'] = runner.model_receipt
            results, control = execute(prepared, runner, emit=emit, reuse=not no_reuse)
            try:
                report['agent'] = dict(status='complete', variants=score_outputs(rows, results), deterministic_control=control)
                failed = any(r['status'] != 'complete' for records in results.values() for r in records.values())
                report['status'] = 'completed_with_failures' if failed else 'complete'
            except Exception as exc:
                report['status'] = 'failed_scoring'
                report['agent'] = dict(status='failed_scoring', error=repr(exc), score_percent=None,
                                       deterministic_control=control)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    main()
