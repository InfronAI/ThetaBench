"""Matched action timings and independent live checks on public CPU cases."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..judge import once
from ..longrun.spec import ACTS, done, key
from ..protocol import identity, load, require
from .env import Control
from .learn import TOOLS, coast, decide, load_agents
from .trees import PUBLIC, rows

LIVE = (
    (1, "gated801"),
    (3, "gated802"),
    (5, "dual801"),
    (7, "ridge"),
    (9, "dqn801"),
    (11, "ppo802"),
)


def event(episodes, i):
    return next(j for j, v in enumerate(episodes[i | 1]["case"]["events"]) if v != "ok")


def measure(episodes, i):
    from ..longrun.engine import Engine

    row = episodes[i]
    t = event(episodes, i)
    start = perf_counter_ns()
    e = Engine(row["case"], "cpu")
    prefix = (0,) * t
    for j in range(t + 1):
        x = e.observe(j)
    elapsed = perf_counter_ns() - start
    t0 = perf_counter_ns()
    w = e.inspect()
    paid = perf_counter_ns() - t0
    require([*x, *w] == row["nodes"][key(prefix)], "Observation mismatch")
    anchor, begin, risk = e.save(), e.before_stage, e.before_risk
    ops = {}
    # Rotate the evaluation order to avoid always timing the same operation first.
    for a in TOOLS[i % len(TOOLS) :] + TOOLS[: i % len(TOOLS)]:
        e.restore(anchor)
        e.before_stage, e.before_risk = begin, risk
        path = (*prefix, a)
        start = perf_counter_ns()
        while True:
            out = e.transition(path)
            if done(path):
                break
            path += (0,)
        cost = perf_counter_ns() - start
        require(out == row["ends"][coast(prefix, a)], "Live endpoint mismatch")
        ops[ACTS[a]] = {"ns": cost, "terminal": out}
    return {"index": i, "stage": t, "prefix_ns": elapsed, "inspect_ns": paid, "ops": ops}


def live(public, i, name, agents, real):
    env = Control(split="dev", public=public, backend="live" if real else "replay")
    start = perf_counter_ns()
    x, _ = env.reset(options={"index": i})
    states = []
    while True:
        a = decide(name, x.copy(), agents)
        states.append([x.tolist(), a])
        x, r, d, _, info = env.step(a)
        if d:
            break
    cost = perf_counter_ns() - start
    env.close()
    return {
        "index": i,
        "policy": name,
        "trace": identity(states),
        "terminal": info,
        "reward": r,
    }, cost


def run(public=PUBLIC, mode="verify"):
    if mode != "verify":
        import torch

        torch.set_num_threads(1)
    f = public / "timings.json"
    data = rows("dev", public)
    agents = load_agents(public)
    observations = []
    checks = []
    if mode != "verify":
        for i in range(len(data)):
            observations.append(measure(data, i))
            print("Checked seven actions from episode", i, flush=True)
        for i, k in LIVE:
            result, cost = live(public, i, k, agents, True)
            checks.append({"live": result, "ns": cost})
    if mode == "write":
        once(
            f,
            {
                "episodes": identity(data),
                "agents": identity(agents),
                "observations": observations,
                "checks": checks,
            },
        )
    doc = load(f)
    require(
        doc["episodes"] == identity(data)
        and doc["agents"] == identity(agents)
        and len(doc["observations"]) == len(data),
        "Timing source changed",
    )
    for i, r in enumerate(doc["observations"]):
        t = event(data, i)
        require(
            r["index"] == i
            and r["stage"] == t
            and min(r["inspect_ns"], r["prefix_ns"]) > 0
            and len(r["ops"]) == 7,
            "Wrong observation time",
        )
        for a in TOOLS:
            u = r["ops"][ACTS[a]]
            require(
                u["ns"] > 0 and u["terminal"] == data[i]["ends"][coast((0,) * t, a)],
                "Wrong action time",
            )
            if observations:
                require(
                    u["terminal"] == observations[i]["ops"][ACTS[a]]["terminal"],
                    "New timing mismatch",
                )
    for j, ((i, k), item) in enumerate(zip(LIVE, doc["checks"], strict=True)):
        result, _ = live(public, i, k, agents, False)
        require(
            item["live"] == result
            and item["ns"] > 0
            and (not checks or checks[j]["live"] == result),
            "Replay does not match live run",
        )
    return {
        ACTS[a]: float(np.median([m["ops"][ACTS[a]]["ns"] for m in doc["observations"]])) / 1e6
        for a in TOOLS
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("write", "audit", "verify"), nargs="?", default="verify")
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    print("Verified timings, median suffix ms", run(a.public, a.mode))
