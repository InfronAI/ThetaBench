"""Per-initialization accounting with observed health and paired tests."""

import numpy as np

from ..longrun.spec import ACTS
from ..protocol import require
from ..v6.stats import interval, paired
from .calibrate import ARCHS
from .learn import KINDS, NAMES, SEEDS, TOOLS
from .protocol import COUNT, MODES, PROBES, grid

GROUPS = {**{k: [k] for k in NAMES[:4]}, **{k: [f"{k}{s}" for s in SEEDS] for k in KINDS}}


def mean(a):
    return float(np.mean(a))


def report(policies):
    groups = {}
    for label, names in GROUPS.items():
        ps = [policies[k] for k in names]
        scores = np.mean([p["seeds"] for p in ps], axis=0)
        alarms = [100 * sum(p["health"]) / COUNT for p in ps]
        rates = np.mean([p["health"] for p in ps], axis=0) * 100
        require(len(scores) == len(rates) == COUNT, "Wrong seed count")
        g = {
            "seeds": scores.tolist(),
            "accuracy": mean(scores),
            "rate": mean(rates),
            "rate_interval": interval(rates),
            "per_policy_rates": alarms,
            "pass": max(alarms) <= 10,
            "arch": {k: mean(scores[i::4]) for i, k in enumerate(ARCHS)},
            "mode": {m: mean([p["mode"][m] for p in ps]) for m in MODES},
        }
        for f in (
            "updates",
            "retained",
            "saved",
            "stops_pct",
            "queries",
            "changes",
            "refused",
            "healthy_delta",
            "downside",
            "drop_pct",
        ):
            g[f] = mean([p[f] for p in ps])
        groups[label] = g

    def compare(a, b):
        return paired(np.subtract(groups[a]["seeds"], groups[b]["seeds"]))

    contrasts = {k: compare("gated", k) for k in ("keep", "ppo", "dual", "undo", "ridge")}
    primary = groups["gated"]["pass"] and contrasts["keep"]["interval"][0] > 0
    return {"groups": groups, "contrasts": contrasts, "success": primary}


def summarize(rows):
    require([r["case"] for r in rows] == grid(), "Wrong formal sample")
    policies = {}
    scores = {}
    for r in rows:
        require(
            len(r["counts"]) == len(r["record"]["ends"])
            and all(type(x) is int and 0 <= x <= 10000 for x in r["counts"]),
            "Bad test numbers",
        )
    for name in NAMES:
        p = [[r["record"]["choices"][mode][name] for mode in MODES] for r in rows]
        allruns = sum(p, [])
        s = (
            np.array(
                [[r["counts"][a["index"]] for a in paths] for r, paths in zip(rows, p, strict=True)]
            )
            / 100.0
        )
        scores[name] = s
        health = [int(a[0]["intervened"]) for a in p]
        d = s[:, 0] - scores["keep"][:, 0]
        policies[name] = {
            "seeds": s.mean(1).tolist(),
            "health": health,
            "accuracy": mean(s),
            "mode": {k: mean(s[:, i]) for i, k in enumerate(MODES)},
            "healthy_delta": mean(d),
            "downside": mean(np.maximum(-d, 0)),
            "drop_pct": 100 * mean(d < -1.0000001),
            "queries": mean([len(a["inspected"]) for a in allruns]),
            "changes": mean([len(a["interventions"]) for a in allruns]),
            "actions": {
                act: sum(a["commands"].count(i) for a in allruns) for i, act in enumerate(ACTS)
            },
            "stops_pct": 100 * mean([a["early_stop"] for a in allruns]),
            **{
                k: mean([a[k] for a in allruns])
                for k in ("updates", "retained", "saved", "refused")
            },
        }
    tools = {}
    for mode in PROBES:
        results = {}
        for a in TOOLS:
            ops = [r["record"]["tools"][mode][str(a)] for r in rows]
            x = (
                np.asarray([r["counts"][op["index"]] for r, op in zip(rows, ops, strict=True)])
                / 100.0
            )
            delta = x - scores["keep"][:, MODES.index(mode)]
            results[ACTS[a]] = {
                "accuracy": mean(x),
                "gain": mean(delta),
                "interval": interval(delta),
                "improved": int((delta > 0).sum()),
                "updates": mean([op["updates"] for op in ops]),
                "retained": mean([op["retained"] for op in ops]),
            }
        tools[mode] = results
    return {"policies": policies, "tools": tools, **report(policies)}
