from __future__ import annotations

from datetime import datetime, timedelta

from gen import RELS, base_context, contacts_state, day_phrase, hour_phrase, iso, num, tools_of


def _e(r):
    return r.choice(ENDS)
