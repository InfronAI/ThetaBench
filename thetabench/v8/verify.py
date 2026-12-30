"""Offline conservation checks on released aggregates. Never opens test data."""

import argparse
import math
from pathlib import Path

import numpy as np

from ..longrun.spec import ACTS
from ..protocol import ROOT, identity, load, require, sha
from .learn import NAMES, TOOLS, load_agents
from .protocol import COUNT, MODES, PROBES
from .stats import report
from .trees import HERE, PUBLIC


def close(a, b):
    require(math.isclose(a, b, rel_tol=0, abs_tol=1e-8), "Different aggregate")


def check(b):
    policies = b["policies"]
    require(
        tuple(policies) == NAMES
        and b["signals"] >= 6 * COUNT
        and b["endpoints"] >= len(MODES) * COUNT,
        "Unexpected cohort",
    )
    for name, p in policies.items():
        require(
            len(p["seeds"]) == len(p["health"]) == COUNT
            and all(0 <= x <= 100 for x in p["seeds"])
            and all(type(x) is int and x in (0, 1) for x in p["health"]),
            "Bad aggregates",
        )
        close(np.mean(p["seeds"]), p["accuracy"])
        require(
            set(p["mode"]) == set(MODES) and set(p["actions"]) == set(ACTS),
            "Incomplete observations",
        )
        close(np.mean(list(p["mode"].values())), p["accuracy"])
        close(p["mode"]["clean"] - policies["keep"]["mode"]["clean"], p["healthy_delta"])
        require(
            p["downside"] >= max(0, -p["healthy_delta"]) - 1e-8
            and 0 <= p["drop_pct"] <= 100 * sum(p["health"]) / COUNT + 1e-8,
            "Invalid health summary",
        )
        require(
            0 <= p["changes"] <= 2 and 0 <= p["queries"] <= 2 and p["refused"] >= 0, "Wrong budget"
        )
        n = COUNT * len(MODES)
        a = p["actions"]
        require(all(type(x) is int and x >= 0 for x in a.values()), "Missing action count")
        close(p["queries"] + p["refused"], a["inspect"] / n)
        close(p["changes"], sum(a[ACTS[i]] for i in (1, 3, 4, 5, 6)) / n)
        close(p["updates"] + p["saved"], 5120)
        close(p["updates"] - p["retained"], (16 * a["undo"] + 64 * a["restore"]) / n)
        close(p["stops_pct"], 100 * a["stop"] / n)
        require(
            32 * a["stop"] / n - 1e-8 <= p["saved"] <= 352 * a["stop"] / n + 1e-8,
            "Bad early stopping credit",
        )
        if name == "keep":
            require(not sum(p["health"]) and a["keep"] == 6 * n, "Unexpected intervention")
    for k, v in report(policies).items():
        require(v == b[k], "Changed seed inference")
    require(tuple(b["tools"]) == PROBES, "Unknown comparison")
    for label, ops in b["tools"].items():
        require(set(ops) == {ACTS[a] for a in TOOLS}, "Missing intervention")
        for k, v in ops.items():
            close(v["accuracy"] - policies["keep"]["mode"][label], v["gain"])
            close(v["updates"] - v["retained"], {"undo": 16, "restore": 64}.get(k, 0))
            if k == "stop":
                require(4768 <= v["updates"] <= 5088, "Bad stop")
                close(v["updates"], b["tools"]["clean"]["stop"]["updates"])
            else:
                close(v["updates"], 5120)
            require(
                0 <= v["improved"] <= COUNT and -100 <= v["interval"][0] <= v["interval"][1] <= 100,
                "Invalid tool gain",
            )
    return b


def verify(public=PUBLIC):
    load_agents(public)
    reg = load(public / "registration.json")
    b = load(public / "leaderboard.json")
    require(
        reg["previous"] == sha(ROOT / "thetabench/v7/manifest.sha256")
        and identity(reg) == b["registered"]
        and reg["version"] == "0.8.0",
        "Bad registration",
    )
    for k, digest in reg["source"].items():
        require(sha(HERE / (k + ".py")) == digest, "Study source changed")
    for k, digest in reg["inputs"].items():
        require(sha(public / (k + ".json")) == digest, "Study inputs changed")
    return check(b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, default=PUBLIC)
    b = verify(p.parse_args().public)
    for k, m in b["groups"].items():
        print(k, round(m["accuracy"], 3), round(m["rate"], 2), m["pass"])
    print("Verified registered criterion", b["success"], b["contrasts"]["keep"]["mean"])
