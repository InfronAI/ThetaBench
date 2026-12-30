"""Seed-clustered statistical inference, Hoeffding safety bounds, and causal decompositions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..protocol import require
from ..v6.stats import interval, paired
from .calibrate import ARCHS
from .learn import NAMES, RL_KINDS, RULE_AND_TREE_NAMES, SEEDS
from .protocol import COUNT, MODES, PROBES, grid
from .spec import ACTS, TOOLS

GROUPS: dict[str, list[str]] = {
    **{k: [k] for k in RULE_AND_TREE_NAMES},
    **{k: [f"{k}{s}" for s in SEEDS] for k in RL_KINDS},
}

CONTRAST_TARGETS: tuple[str, ...] = (
    "keep",
    "free_probe",
    "weight_undo",
    "telemetry_undo",
    "fixed_forest",
    "gated",
    "ppo",
    "dual",
    "dqn",
)


def mean(arr: Any) -> float:
    return float(np.mean(arr))


def hoeffding_upper_95(rate_pct: float, n_clusters: int) -> float:
    eps = math.sqrt(math.log(20.0) / (2.0 * max(1, n_clusters)))
    return min(100.0, rate_pct + 100.0 * eps)


def report(policies: dict[str, Any]) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for label, members in GROUPS.items():
        ps = [policies[k] for k in members]
        scores = np.mean([p["seeds"] for p in ps], axis=0)
        alarms = [100.0 * sum(p["health"]) / COUNT for p in ps]
        rates = np.mean([p["health"] for p in ps], axis=0) * 100.0
        require(len(scores) == len(rates) == COUNT, "Unexpected seed count in stats")
        obs_rate = mean(rates)
        g: dict[str, Any] = {
            "seeds": scores.tolist(),
            "accuracy": mean(scores),
            "rate": obs_rate,
            "rate_interval": interval(rates),
            "hoeffding_95": round(hoeffding_upper_95(obs_rate, COUNT), 4),
            "per_policy_rates": alarms,
            "pass": max(alarms) <= 10.0,
            "arch": {k: mean(scores[i::4]) for i, k in enumerate(ARCHS)},
            "mode": {m: mean([p["mode"][m] for p in ps]) for m in MODES},
        }
        for field in (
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
            g[field] = mean([p[field] for p in ps])
        groups[label] = g

    def compare(a: str, b: str) -> dict[str, Any]:
        return paired(np.subtract(groups[a]["seeds"], groups[b]["seeds"]))

    contrasts = {k: compare("active_forest", k) for k in CONTRAST_TARGETS}
    ablation_chain = {
        "moment_telemetry_gain": compare("telemetry_undo", "weight_undo"),
        "multi_action_remedy_gain": compare("fixed_forest", "telemetry_undo"),
        "active_query_timing_gain": compare("active_forest", "fixed_forest"),
    }
    primary_ok = (
        bool(groups["active_forest"]["pass"])
        and contrasts["keep"]["interval"][0] > 0.0
        and contrasts["free_probe"]["interval"][0] > 0.0
        and contrasts["weight_undo"]["interval"][0] > 0.0
    )
    return {
        "groups": groups,
        "contrasts": contrasts,
        "ablations": ablation_chain,
        "success": primary_ok,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    require([r["case"] for r in rows] == grid(), "Formal sample does not match registered grid")
    policies: dict[str, Any] = {}
    scores: dict[str, np.ndarray] = {}
    for r in rows:
        require(
            len(r["counts"]) == len(r["record"]["ends"])
            and all(type(x) is int and 0 <= x <= 10000 for x in r["counts"]),
            "Malformed held-out test counts",
        )
    for name in NAMES:
        p = [[r["record"]["choices"][mode][name] for mode in MODES] for r in rows]
        allruns = sum(p, [])
        s = (
            np.array(
                [[r["counts"][a["index"]] for a in paths] for r, paths in zip(rows, p, strict=True)],
                dtype=np.float64,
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
            "downside": mean(np.maximum(-d, 0.0)),
            "drop_pct": 100.0 * mean(d < -1.0000001),
            "queries": mean([len(a["inspected"]) for a in allruns]),
            "changes": mean([len(a["interventions"]) for a in allruns]),
            "actions": {
                act: sum(a["commands"].count(i) for a in allruns) for i, act in enumerate(ACTS)
            },
            "stops_pct": 100.0 * mean([a["early_stop"] for a in allruns]),
            **{
                k: mean([a[k] for a in allruns])
                for k in ("updates", "retained", "saved", "refused")
            },
        }
    tools: dict[str, dict[str, Any]] = {}
    for mode in PROBES:
        results: dict[str, Any] = {}
        for a in TOOLS:
            ops = [r["record"]["tools"][mode][str(a)] for r in rows]
            x = (
                np.asarray(
                    [r["counts"][op["index"]] for r, op in zip(rows, ops, strict=True)],
                    dtype=np.float64,
                )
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
