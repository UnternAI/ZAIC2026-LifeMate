from __future__ import annotations
import argparse
from collections import Counter
import csv
import html
import io
from pathlib import Path


def reasoning(first):
    metrics = first.get('metrics', {})
    if metrics.get('reasoning_availability') != 'available':
        return None
    return next((v for v in metrics.get('reasoning_fields', {}).values() if isinstance(v,str) and v.strip()), None)


def export(out, counter=None):
    out=Path(out)
    _,rows,overview,_=collect(out,counter)
    for name,value in render(rows,overview).items():
        (out/name).write_text(value,encoding='utf-8')
    return overview


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path);a=p.parse_args()
    print(canonical(export(a.out)))
    if a.zip:print(canonical(build_zip(a.out,a.zip)))
