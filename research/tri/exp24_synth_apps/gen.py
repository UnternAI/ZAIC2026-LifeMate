from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime


def num(n, r):
    return NUMW[n] if n <= 10 and r.random() < 0.6 else str(n)


def base_context(r, apps):
    now = datetime(2026, r.choice([11, 12]), r.randint(1, 26), r.randint(7, 20), r.choice([0, 15, 30, 45]))
    city = r.choice(HOME)
    return now, {"current_time": iso(now), "timezone": "Asia/Ho_Chi_Minh", "city": city, "installed": apps}


TOOLS = {}


def tools_of(rt, app):
    return [t["name"] for a in rt["catalog"]["apps"] if a["id"] == app for t in a["tools"]]


def coach_state(r, now, home, dest, day):
    trips, k = [], 0
    for d_off in (0, 1):
        dd = day + timedelta(days=d_off)
        for h, cls in r.sample([(6, "giuong_nam"), (7, "ghe_ngoi"), (8, "limousine"), (9, "giuong_nam"), (13, "ghe_ngoi"),
                                (15, "limousine"), (21, "giuong_nam"), (22, "giuong_nam")], 4 if d_off == 0 else 2):
            k += 1
            dep = dd.replace(hour=h, minute=r.choice([0, 30]))
            trips.append({"id": f"tr_{k:02d}", "operator": r.choice(OPERATORS), "origin": home, "destination": dest,
                          "depart_at": iso(dep), "arrive_at": iso(dep + timedelta(hours=r.randint(5, 9))), "seat_class": cls,
                          "price": {"ghe_ngoi": 180000, "giuong_nam": 260000, "limousine": 340000}[cls] + r.choice([0, 20000, 40000]),
                          "seats_left": r.choice([0, 2, 5, 12, 20])})
    other = r.choice([c for c in CITIES if c != dest])
    k += 1
    trips.append({"id": f"tr_{k:02d}", "operator": r.choice(OPERATORS), "origin": home, "destination": other,
                  "depart_at": iso(day.replace(hour=8)), "arrive_at": iso(day.replace(hour=14)), "seat_class": "ghe_ngoi",
                  "price": 200000, "seats_left": 15})
    r.shuffle(trips)
    return {"trips": trips, "tickets": []}


def all_gens(round_=1):
    import apps_flow
    import gen_flow
    if round_ == 2:
        g = {}
        for c in apps_flow.CART_APPS:
            g[c["id"]] = ((lambda c: lambda r, rt, k: gen_flow.gen_cart(r, rt, c, k))(c), CART_KINDS)
        for c in apps_flow.TWO_APPS:
            g[c["id"]] = ((lambda c: lambda r, rt, k: gen_flow.gen_two(r, rt, c, k))(c), TWO_KINDS)
        return g
    import apps_generic
    import gen_generic
    g = dict(GENS)
    for c in apps_generic.SLOT_APPS:
        g[c["id"]] = ((lambda c: lambda r, rt, k: gen_generic.gen_slot(r, rt, c, k))(c), SLOT_KINDS)
    for c in apps_generic.ORDER_APPS:
        g[c["id"]] = ((lambda c: lambda r, rt, k: gen_generic.gen_order(r, rt, c, k))(c), ORDER_KINDS)
    return g


def tidy(u: str) -> str:

    w = u.split()
    out = [x for i, x in enumerate(w) if i == 0 or x.lower().strip(",.") != w[i - 1].lower().strip(",.")]
    return " ".join(out).replace(" ,", ",")


if __name__ == "__main__":
    main()
