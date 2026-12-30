"""Matched 7-action execution timings and live-vs-replay consistency checks on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from ..judge import once
from ..protocol import identity, load, require
from .env import DiagnoseEnv
from .learn import decide, load_agents
from .spec import ACTS, PUBLIC, TOOLS, done, key
from .trees import rows

LIVE_SAMPLES: tuple[tuple[int, str], ...] = (
    (1, "active_forest"),
    (3, "fixed_forest"),
    (5, "telemetry_undo"),
    (7, "weight_undo"),
    (9, "gated811"),
    (11, "dual811"),
)


def coast(prefix: tuple[int, ...], action: int) -> str:
    p = (*prefix, action)
    while not done(p):
        p = (*p, 0)
    return "s" + "".join(map(str, p))


def first_event_stage(episodes: list[dict[str, Any]], idx: int) -> int:
    return next(j for j, v in enumerate(episodes[idx | 1]["case"]["events"]) if v != "ok")


def measure_one(episodes: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    row = episodes[idx]
    t = first_event_stage(episodes, idx)
    t0 = perf_counter_ns()
    from .engine import DiagnoseEngine

    eng = DiagnoseEngine(row["case"], "cpu", verify_permutation=True)
    prefix = (0,) * t
    obs: list[float] = []
    for j in range(t + 1):
        res = eng.observe(0) if j == 0 else eng.transition((0,) * j)
        assert isinstance(res, list)
        obs = res
    prefix_ns = perf_counter_ns() - t0
    tp = perf_counter_ns()
    paid = eng.inspect(t)
    inspect_ns = perf_counter_ns() - tp
    require([*obs, *paid] == row["nodes"][key(prefix)], "Live node telemetry diverged from replay tree")

    anchor, begin, risk = eng.save(), eng.before_stage, eng.before_risk
    ops: dict[str, Any] = {}
    rotated = TOOLS[idx % len(TOOLS) :] + TOOLS[: idx % len(TOOLS)]
    for a in rotated:
        eng.restore(anchor)
        eng.before_stage, eng.before_risk = begin, risk
        path = (*prefix, a)
        ta = perf_counter_ns()
        while True:
            out = eng.transition(path)
            if done(path):
                break
            path += (0,)
        cost_ns = perf_counter_ns() - ta
        assert isinstance(out, dict)
        require(out == row["ends"][coast(prefix, a)], "Live terminal outcome diverged from replay tree")
        ops[ACTS[a]] = {"ns": cost_ns, "terminal": out}
    return {
        "index": idx,
        "stage": t,
        "prefix_ns": prefix_ns,
        "inspect_ns": inspect_ns,
        "ops": ops,
    }


def live_episode(
    public: Path, idx: int, policy_name: str, agents: dict[str, Any], real: bool
) -> tuple[dict[str, Any], int]:
    env = DiagnoseEnv(split="dev", public=public, backend="live" if real else "replay")
    t0 = perf_counter_ns()
    x, _ = env.reset(options={"index": idx})
    states: list[list[Any]] = []
    while True:
        act = decide(policy_name, x.copy(), agents)
        states.append([x.tolist(), act])
        x, rew, d, _, info = env.step(act)
        if d:
            break
    cost_ns = perf_counter_ns() - t0
    env.close()
    return {
        "index": idx,
        "policy": policy_name,
        "trace": identity(states),
        "terminal": info,
        "reward": rew,
    }, cost_ns


def run(public: Path = PUBLIC, mode: str = "verify") -> dict[str, float]:
    if mode != "verify":
        import torch

        torch.set_num_threads(1)
    f = public / "timings.json"
    data = rows("dev", public)
    agents = load_agents(public)
    observations: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    if mode != "verify":
        for i in range(len(data)):
            observations.append(measure_one(data, i))
            print(f"Timed 7 actions on dev episode {i:02d}/{len(data)}", flush=True)
        for idx, pol in LIVE_SAMPLES:
            result, cost_ns = live_episode(public, idx, pol, agents, True)
            checks.append({"live": result, "ns": cost_ns})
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
        "Timing audit bindings changed",
    )
    for i, r in enumerate(doc["observations"]):
        t = first_event_stage(data, i)
        require(
            r["index"] == i
            and r["stage"] == t
            and min(r["inspect_ns"], r["prefix_ns"]) > 0
            and len(r["ops"]) == 7,
            "Invalid timing observation record",
        )
        for a in TOOLS:
            u = r["ops"][ACTS[a]]
            require(
                u["ns"] > 0 and u["terminal"] == data[i]["ends"][coast((0,) * t, a)],
                "Action timing terminal mismatch",
            )
    for j, ((idx, pol), item) in enumerate(zip(LIVE_SAMPLES, doc["checks"], strict=True)):
        replayed, _ = live_episode(public, idx, pol, agents, False)
        require(
            item["live"] == replayed
            and item["ns"] > 0
            and (not checks or checks[j]["live"] == replayed),
            "Replay vs live trajectory mismatch",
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
    print("Verified v1.1 action timings (ms):", run(a.public, a.mode))
