import argparse
import json
from pathlib import Path
from user_speech import build, render, coverage_ok
from speech_check import check, evidence_for_item, lang_tags


def rows(path):
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audio_key(value):
    return value.replace('\\', '/').removeprefix('btc/')


def indexed(path, session=False):
    out = {}
    for row in rows(path):
        k = (str(row['id']), audio_key(row['audio'])) if session else audio_key(row['audio'])
        if k in out and out[k] != row:
            raise ValueError(f'Conflicting duplicate key: {k}')
        out[k] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True, help='Input episodes JSONL; labels are not used')
    ap.add_argument('--gip-details', type=Path, required=True)
    ap.add_argument('--whisper', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--checked', action='store_true', help='Opt-in context-only checked suggestion beside raw text')
    ap.add_argument('--lang', action='store_true', help='Opt-in EN_VI language tags (independent of --checked)')
    a = ap.parse_args()
    gip, whisper = indexed(a.gip_details, session=True), indexed(a.whisper)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + '.tmp')
    count = 0
    with tmp.open('w', encoding='utf-8') as f:
        for item in rows(a.items):
            evidence = evidence_for_item(item)
            turns = [h for h in item.get('history', []) if h.get('role') == 'user'] + [item]
            for i, turn in enumerate(turns):
                audio = turn['audio']
                g = gip[(str(item['id']), audio_key(audio))]
                w = whisper[audio_key(audio)]
                block = build({'main': g['text'], 'alt_plain': g['raw_plain'], 'alt_whisper': w['text']})
                if not coverage_ok(block):
                    raise ValueError(f'Alignment coverage failed: {item["id"]}')
                checked = check(block, evidence[audio]) if a.checked else None
                tags = lang_tags(block, evidence[audio]) if a.lang else None
                result = {'id': item['id'], 'audio': audio, 'text': g['text'],
                          'hypotheses': block['raw'], 'slots': block['slots'],
                          'user_speech': render(block, history=i < len(turns)-1, check=checked, lang=tags)}
                if checked is not None:
                    result['check'] = checked
                if tags is not None:
                    result['lang'] = tags
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                count += 1
    tmp.replace(a.out)
    print(json.dumps({'turns': count, 'output': str(a.out)}))


if __name__ == '__main__':
    main()
