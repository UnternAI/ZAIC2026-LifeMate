from __future__ import annotations

from datetime import datetime, timedelta

from gen import NUMW, RELS, base_context, day_phrase, hour_phrase, iso, num, tools_of


def _end(r):
    return r.choice(ENDS)
