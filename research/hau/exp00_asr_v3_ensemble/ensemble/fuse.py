import argparse
import json
from pathlib import Path
from user_speech import build, render, coverage_ok, SOURCES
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


if __name__ == '__main__':
    main()
