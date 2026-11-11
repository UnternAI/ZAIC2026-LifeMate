from __future__ import annotations

import datetime as dt
import random
import re


class People:


    def __init__(self, rng: random.Random, foreign_rate=0.06):
        self.rng, self.foreign_rate, self.p = rng, foreign_rate, {}


PH = re.compile(
    r"\{\{(P\d+(?:\.given|\.title)?|PHONE\d+|D[+-]\d+(?:T\d{2}:\d{2})?|D0(?:T\d{2}:\d{2})?|M\d+-\d+)\}\}"
)


def fill(obj, now: dt.datetime, people: People, rng: random.Random):

    if isinstance(obj, dict):

        return {
            (fill(k, now, people, rng) if isinstance(k, str) else k): fill(
                v, now, people, rng
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [fill(v, now, people, rng) for v in obj]
    if not isinstance(obj, str) or "{{" not in obj:
        return obj


    full = PH.fullmatch(obj)
    if full and full.group(1).startswith("M"):
        return int(one(full))
    return PH.sub(one, obj)
