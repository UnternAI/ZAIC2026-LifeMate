import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vendor'))
from asr_post import normalize_variants
from hotwords import build_hotwords, format_hotwords
from textnorm_frozen import key, norm

SR = 16000


class Gipformer:
    """Zipformer transducer qua sherpa-onnx, fp32, CPU. Cùng cấu hình với lifemate.asr.Gipformer."""

    def __init__(self, model_dir, threads, hotwords, score, beam, bp):
        import sherpa_onnx

        d = Path(model_dir)
        kw = dict(num_threads=threads, sample_rate=SR, feature_dim=80, decoding_method='modified_beam_search', max_active_paths=beam, blank_penalty=bp)
        if hotwords:
            kw.update(modeling_unit='bpe', bpe_vocab=str(d / 'bpe.vocab'), hotwords_score=score)
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=str(d / 'encoder.onnx'), decoder=str(d / 'decoder.onnx'), joiner=str(d / 'joiner.onnx'), tokens=str(d / 'tokens.txt'), **kw)

    def transcribe(self, arrays, hw=None, batch=24):
        out = []
        for i in range(0, len(arrays), batch):
            streams = []
            for x in arrays[i:i + batch]:
                s = self.rec.create_stream(hotwords=hw) if hw else self.rec.create_stream()
                s.accept_waveform(SR, x)
                streams.append(s)
            self.rec.decode_streams(streams)
            out += [s.result.text.strip().lower() for s in streams]
        return out


def load_audio(path, stats):
    """Tiền xử lý: chỉ đưa về đúng định dạng model cần. Không VAD, không khử nhiễu vì đã đo là không tốt hơn audio gốc."""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype='float32')
    if x.ndim > 1:
        stats['đưa về mono'] += 1
        x = x.mean(axis=1, dtype='float32')
    if sr != SR:
        stats['đổi tần số lấy mẫu'] += 1
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype('float32')
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('audio rỗng hoặc có giá trị lỗi')
    return x


def fallback(main, base, theta):
    """Câu ngắn bất thường so với câu dự phòng thì lấy câu dự phòng."""
    return base if len(norm(main)) < theta * len(norm(base)) else main


class GipDecoder:
    def __init__(self, config=HERE / 'config.json', threads=8):
        with config.open(encoding='utf-8') as stream:
            c = self.config = json.load(stream)
        model_dir = self.model_dir = (config.parent / c['model_dir']).resolve()
        self.plain = Gipformer(model_dir, threads, False, 0, c['backup_beam'], 0.0)
        self.hot4 = Gipformer(model_dir, threads, True, c['backup_score'], c['backup_beam'], 0.0)
        self.main = Gipformer(model_dir, threads, True, c['score'], c['beam'], c['blank_penalty'])

    def decode(self, item, waves):
        c = self.config
        main_hotwords = format_hotwords(build_hotwords(
            item, mode=c['hotword_mode'], max_n=c['max_hotwords'], min_syl=c['min_syllables']))
        backup_hotwords = format_hotwords(build_hotwords(item, mode=c['hotword_mode'], max_n=20, min_syl=2))
        return list(zip(self.plain.transcribe(waves), self.hot4.transcribe(waves, backup_hotwords),
                        self.main.transcribe(waves, main_hotwords), strict=True))

    def select(self, plain, hot4, main):
        theta = self.config['guard_theta']
        chosen = fallback(main, fallback(hot4, plain, theta), theta)
        text = normalize_variants(chosen) if 'variants' in self.config['post'] else chosen
        return text, chosen


def candidates(rows):
    seen, out = set(), []
    for t in rows:
        k = tuple(key(z) for z in norm(t))
        if k and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--jsonl', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=HERE / 'config.json')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    decoder = GipDecoder(a.config, a.threads)
    C, model_dir = decoder.config, decoder.model_dir
    load_s = time.time() - t0
    print(f'nạp 3 bộ giải mã {load_s:.1f}s', flush=True)
    items = [json.loads(x) for x in open(a.root / a.jsonl, encoding='utf-8') if x.strip()]
    if a.limit:
        items = items[:a.limit]
    part = a.out / 'asr_detail.jsonl.part'
    done = {}
    if part.exists():
        keep = 0
        with open(part, 'rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    break
                r = json.loads(line)
                done.setdefault(r['id'], []).append(r)
                keep += len(line)
        os.truncate(part, keep)
    stats = {'đưa về mono': 0, 'đổi tần số lấy mẫu': 0, 'dự phòng': 0, 'không chắc': 0}
    errors, lat = [], []
    with open(part, 'a', encoding='utf-8') as f:
        for k, x in enumerate(items):
            if x['id'] in done:
                continue
            aud = [h['audio'] for h in x.get('history', []) if h.get('role') == 'user'] + [x['audio']]
            roles = ['history'] * (len(aud) - 1) + ['final']
            try:
                xs = [load_audio(a.root / p, stats) for p in aud]
                t = time.time()
                decoded = decoder.decode(x, xs)
                dt = time.time() - t
                lat.append(dt)
            except Exception as e:
                errors.append(dict(id=x['id'], error=str(e)[:200]))
                print('LỖI', x['id'], str(e)[:120], flush=True)
                continue
            for au, ro, (pi, hi, mi) in zip(aud, roles, decoded, strict=True):
                text, chosen = decoder.select(pi, hi, mi)
                cand = candidates([text, normalize_variants(mi), normalize_variants(hi), normalize_variants(pi)])
                stats['dự phòng'] += chosen != mi
                stats['không chắc'] += len(cand) > 1
                f.write(json.dumps(dict(audio=au, id=x['id'], role=ro, text=text, raw_main=mi, raw_hot4=hi, raw_plain=pi, used_fallback=chosen != mi, candidates=cand, uncertain=len(cand) > 1, session_s=round(dt, 3)), ensure_ascii=False) + '\n')
            f.flush()
            if (k + 1) % 50 == 0:
                print(f'{k + 1}/{len(items)} phiên, {time.time() - t0:.0f}s', flush=True)
    rows = [json.loads(line) for line in open(part, encoding='utf-8')]
    want = sum(len([h for h in x.get('history', []) if h.get('role') == 'user']) + 1 for x in items)
    empty = sum(not r['text'].strip() for r in rows)
    s = sorted(lat)
    report = dict(items=len(items), turns=len(rows), turns_expected=want, empty_text=empty, errors=errors, new_stats=stats, config=C, load_s=round(load_s, 2),
                  session_s=dict(p50=round(s[len(s) // 2], 3), p90=round(s[int(.9 * len(s))], 3), p99=round(s[int(.99 * len(s))], 3), max=round(s[-1], 3), n=len(s)) if s else None,
                  model_sha256={n: hashlib.sha256((model_dir / n).read_bytes()).hexdigest() for n in ('encoder.onnx', 'decoder.onnx', 'joiner.onnx', 'tokens.txt')})
    (a.out / 'run_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    if errors or len(rows) != want:
        print(f'CHƯA ĐỦ: {len(rows)}/{want} lượt, {len(errors)} phiên lỗi; không tạo asr_output.json. Chạy lại để thử tiếp.', flush=True)
        sys.exit(2)
    order = {r['audio']: r for r in rows}
    tmp = a.out / 'asr_output.json.tmp'
    tmp.write_text(json.dumps([dict(audio=r['audio'], text=r['text']) for r in rows], ensure_ascii=False, indent=0), encoding='utf-8')
    tmp.replace(a.out / 'asr_output.json')
    part.replace(a.out / 'asr_detail.jsonl')
    print(f'ASR_PIPELINE_DONE {len(order)} lượt, {empty} câu trống, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
