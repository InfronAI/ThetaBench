"""Offline accounting, conservation, and contrast verification for ThetaBench 1.1."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..protocol import ROOT, identity, load, require, sha
from .learn import NAMES, load_agents
from .protocol import COUNT, MODES, PROBES
from .spec import ACTS, BLOCK, HERE, PUBLIC, RISK, STEPS, TOOLS
from .stats import report


def close(a: float, b: float) -> None:
    require(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-8), f"Aggregate mismatch: {a} != {b}")


def check(b: dict[str, Any]) -> dict[str, Any]:
    policies = b["policies"]
    require(
        tuple(policies) == NAMES
        and b["signals"] >= 6 * COUNT
        and b["endpoints"] >= len(MODES) * COUNT,
        "Unexpected cohort dimensions in leaderboard",
    )
    for name, p in policies.items():
        require(
            len(p["seeds"]) == len(p["health"]) == COUNT
            and all(0.0 <= x <= 100.0 for x in p["seeds"])
            and all(type(x) is int and x in (0, 1) for x in p["health"]),
            f"Malformed per-seed aggregates for {name}",
        )
        close(float(np.mean(p["seeds"])), p["accuracy"])
        require(
            set(p["mode"]) == set(MODES) and set(p["actions"]) == set(ACTS),
            f"Missing mode or action breakdown for {name}",
        )
        close(float(np.mean(list(p["mode"].values()))), p["accuracy"])
        close(p["mode"]["clean"] - policies["keep"]["mode"]["clean"], p["healthy_delta"])
        require(
            p["downside"] >= max(0.0, -p["healthy_delta"]) - 1e-8
            and 0.0 <= p["drop_pct"] <= 100.0 * sum(p["health"]) / COUNT + 1e-8,
            "Invalid healthy downside accounting",
        )
        require(
            0.0 <= p["changes"] <= 2.0 and 0.0 <= p["queries"] <= 2.0 and p["refused"] >= 0.0,
            "Budget violation in aggregate metrics",
        )
        n = COUNT * len(MODES)
        acts = p["actions"]
        require(all(type(x) is int and x >= 0 for x in acts.values()), "Non-integer action counts")
        close(p["queries"] + p["refused"], acts["inspect"] / n)
        close(p["changes"], sum(acts[ACTS[i]] for i in (1, 3, 4, 5, 6)) / n)
        close(p["updates"] + p["saved"], float(STEPS))
        close(p["updates"] - p["retained"], (RISK * acts["undo"] + BLOCK * acts["restore"]) / n)
        close(p["stops_pct"], 100.0 * acts["stop"] / n)
        require(
            32.0 * acts["stop"] / n - 1e-8 <= p["saved"] <= 352.0 * acts["stop"] / n + 1e-8,
            "Invalid early-stopping compute credit",
        )
        if name == "keep":
            require(not sum(p["health"]) and acts["keep"] == 6 * n, "Keep baseline intervened")
        if name == "free_probe":
            require(acts["inspect"] == 0, "Free probe consumed paid inspections")

    recomputed = report(policies)
    for k, v in recomputed.items():
        require(v == b[k], f"Seed statistical inference mismatch on {k}")

    require(tuple(b["tools"]) == PROBES, "Missing single-action probe modes")
    for label, ops in b["tools"].items():
        require(set(ops) == {ACTS[a] for a in TOOLS}, "Incomplete tool interventions")
        for k, v in ops.items():
            close(v["accuracy"] - policies["keep"]["mode"][label], v["gain"])
            close(v["updates"] - v["retained"], float({"undo": RISK, "restore": BLOCK}.get(k, 0)))
            if k == "stop":
                require(STEPS - 352 <= v["updates"] <= STEPS - 32, "Invalid early stop step count")
                close(v["updates"], b["tools"]["clean"]["stop"]["updates"])
            else:
                close(v["updates"], float(STEPS))
            require(
                0 <= v["improved"] <= COUNT
                and -100.0 <= v["interval"][0] <= v["interval"][1] <= 100.0,
                "Invalid single-action gain interval",
            )
    return b


def verify(public: Path = PUBLIC) -> dict[str, Any]:
    load_agents(public)
    reg = load(public / "registration.json")
    b = load(public / "leaderboard.json")
    require(
        reg["previous"] == sha(ROOT / "thetabench/v10/manifest.sha256")
        and identity(reg) == b["registered"]
        and reg["version"] == "1.1.0",
        "Registration chain verification failed",
    )
    for k, digest in reg["source"].items():
        require(sha(HERE / (k + ".py")) == digest, f"Registered source modified: {k}.py")
    for k, digest in reg["inputs"].items():
        require(sha(public / (k + ".json")) == digest, f"Registered input modified: {k}.json")
    return check(b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, default=PUBLIC)
    b = verify(p.parse_args().public)
    for k, m in b["groups"].items():
        print(f"{k:15s} acc={m['accuracy']:6.3f}%  healthy={m['rate']:5.2f}%  pass={m['pass']}")
    print(
        "Primary criterion:",
        b["success"],
        "gain vs keep:",
        round(b["contrasts"]["keep"]["mean"], 3),
        "gain vs weight_undo:",
        round(b["contrasts"]["weight_undo"]["mean"], 3),
    )
