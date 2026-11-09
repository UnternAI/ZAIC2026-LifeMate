from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from timewords import WD, future_slot, iso, say_clock, say_day, say_minutes, say_when

ASK = "sys.ask_missing_info"


@dataclass
class Task:
    phrase: str
    keep: list
    calls: list
    apps: list


@dataclass
class Case:
    utter: str
    keep: list
    calls: list
    apps: list
    state: dict
    behaviour: str
    family: str
    meta: dict = field(default_factory=dict)


def C(name, **args):
    return {"name": name, "arguments": args}


class World:


    def __init__(self, rng, now: datetime):
        import random
        self.rng, self.now, self.state = rng, now, {}
        self.alt = random.Random(rng.randrange(1 << 30))

    def _app(self, app):
        if app not in self.state:
            getattr(self, f"_init_{app}")()
        return self.state[app]


    def _init_laundry(self):
        r = self.rng
        svcs = [{"id": f"svc_{i + 1:02d}", "name": n, "price_per_kg": p} for i, (n, p, _) in enumerate(SERVICES)]
        orders = []
        for i in range(r.randint(0, 3)):
            t = future_slot(r, self.now, days=(0, 6), hours=(8, 19), minute_step=30)
            orders.append({"id": f"ord_{i + 1:02d}", "service_code": r.choice(svcs)["id"], "weight_kg": r.choice([2, 3, 4, 5]),
                           "pickup_at": iso(t), "status": r.choice(["waiting", "waiting", "picked", "done"])})
        self.state["laundry"] = {"services": svcs, "orders": orders}


    def _init_ferry(self):
        r = self.rng
        routes = r.sample(ROUTES, 2)
        trips, k = [], 0
        for a, b in routes:
            for dd in range(0, 8):
                day = self.now.date() + timedelta(days=dd)
                hours = sorted(r.sample(range(6, 17), r.randint(2, 4)))
                for h in hours:
                    k += 1
                    dep = datetime(day.year, day.month, day.day, h, r.choice([0, 15, 30, 45]), tzinfo=self.now.tzinfo)
                    trips.append({"id": f"trip_{k:03d}", "from_port": a, "to_port": b, "depart_at": iso(dep),
                                  "arrive_at": iso(dep + timedelta(minutes=r.choice([90, 120, 150, 165]))),
                                  "fare_vnd": r.choice([180000, 230000, 290000, 340000, 420000]), "seats_left": r.randint(3, 40)})
        self.state["ferry"] = {"trips": trips, "tickets": []}


    def _init_cowork(self):
        r = self.rng
        floors = r.sample([2, 3, 4, 5, 6], 3)
        desks, k = [], 0
        for f in floors:
            for kind in r.sample(["quiet", "standard", "booth"], r.randint(2, 3)):
                k += 1
                desks.append({"id": f"desk_{f}{kind[0].upper()}{k:02d}", "floor": f, "kind": kind, "window": r.random() < 0.5})
        self.state["cowork"] = {"desks": desks, "bookings": []}


    def _init_sms(self):
        self.state["sms"] = {"messages": []}

    def _init_reminders(self):
        self.state["reminders"] = {"reminders": []}

    def _init_notes(self):
        self.state["notes"] = {"notes": []}

    def get(self, app):
        return self._app(app)


def _tank(W):
    q = W.get("aquarium")
    t = W.rng.choice(q["tanks"])
    return t, t["name"][0].lower() + t["name"][1:]


def _join(phrases, rng):
    out = phrases[0]
    for p in phrases[1:]:
        out += rng.choice(CONNECT) + p
    return out[0].upper() + out[1:]


def _case(W, tasks, family, behaviour, **meta):
    calls = [c for t in tasks for c in t.calls]
    apps = list(dict.fromkeys(a for t in tasks for a in t.apps))
    return Case(_join([t.phrase for t in tasks], W.rng), [k for t in tasks for k in t.keep], calls, apps, W.state, behaviour, family,
                meta)


def f_multi(rng, now):
    W = World(rng, now)
    k = rng.choice([2, 2, 3])
    kinds = rng.sample([x for x in ATOMIC if x != "note"], k)
    if len({APP_OF[x] for x in kinds}) < k:
        return None
    tasks = [ATOMIC[x](W) for x in kinds]
    if any(t is None for t in tasks):
        return None
    case = _case(W, tasks, "multi", "act", task_kinds=kinds, order="interleaved")
    if rng.random() < 0.5:
        reads = [c for c in case.calls if c["name"].split(".")[1] in READ_NAMES]
        case.calls = reads + [c for c in case.calls if c not in reads]
        case.meta["order"] = "reads_first"
    return case


def f_ask_part(rng, now):
    W = World(rng, now)
    ask_kind = rng.choice(list(ASKABLE))
    others = [x for x in ATOMIC if APP_OF[x] != APP_OF[ask_kind] and x != "note"]
    first = [ATOMIC[x](W) for x in rng.sample(others, rng.choice([1, 1, 2]))]
    last = ATOMIC[ask_kind](W, drop=ASKABLE[ask_kind])
    if last is None or any(t is None for t in first):
        return None
    return _case(W, first + [last], "ask_part", "ask", asked=ASKABLE[ask_kind])
