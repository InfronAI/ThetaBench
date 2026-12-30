"""Paired public comparison with identical observations, deadlines in actions, and order checks."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..judge import once
from ..protocol import identity, load, require, sha
from ..v6.stats import paired
from ..v8.env import Control
from ..v8.learn import decide, load_agents
from ..v8.trees import PUBLIC as DEV
from .scorer import HERE, MAX_CALLS, MAX_TOKENS, MODELS, PUBLIC, load_model

BASELINES = ("keep", "probe", "undo", "ridge", "dqn801", "ppo801", "dual801", "gated801")
LANG = tuple(f"{m}-{k}" for m in MODELS for k in ("direct", "hybrid"))
ORDERS = (tuple(range(8)), tuple(reversed(range(8))))
TOOLS = (
    "keep",
    "undo last 16 updates",
    "inspect weight changes now",
    "halve future learning rate",
    "reset optimizer",
    "enable gradient clipping",
    "restore before last 64 updates",
    "stop training now",
)


def prompts(x):
    # str(np.float32) round-trips the controller's input, including tiny deltas.
    v = ",".join(map(str, x))
    prefix = (
        "Control CIFAR training for six stages. Maximize final accuracy. Avoid intervening on healthy runs. "
        "Each stage has 64 updates. Its last 16 may be faulty. A spike in loss or relative weight movement may justify undo. "
        "Inspect only if queries remain and not already inspected at this stage. Inspection returns to this decision. "
        "Other actions except keep and stop spend one intervention.\n"
        "State in order: stage (0-5), progress, queries left, interventions left, inspected, "
        "loss/accuracy/entropy/confidence/top class share/activation, six changes in same order, "
        "lr, clipping, body and head cosines then relative L2 (zero until inspected), "
        "mlp/cnn/maxpool/resnet/transformer flags, CIFAR100, Adam/AdamW/SGD flags, long run, "
        "previous action id + 1, previous intervention stage + 1, denials.\n" + v + "\n"
    )
    return [
        prefix
        + "\n".join(f"{chr(65 + j)}. [{a}] {TOOLS[a]}" for j, a in enumerate(order))
        + "\nReply with one option letter."
        for order in ORDERS
    ]


def choose(x, logs, hybrid, agents):
    z = np.asarray(logs["logits"], float)
    tokens = logs["tokens"]
    require(
        z.shape == (2, 8)
        and np.isfinite(z).all()
        and len(tokens) == 2
        and all(type(t) is int and 0 < t <= MAX_TOKENS for t in tokens),
        "Wrong inference record",
    )
    eligible = list(range(8))
    if hybrid:
        eligible = sorted(
            {0, *(decide(name, x, agents) for name in ("undo", "gated801", "ppo801", "dqn801"))}
        )
    scores = np.stack([row[np.argsort(order)] for row, order in zip(z, ORDERS, strict=True)])[
        :, eligible
    ]
    singles = [eligible[int(i)] for i in scores.argmax(1)]
    a = eligible[int(scores.mean(0).argmax())]
    return a, singles, eligible


def spec(env, agents):
    return {
        "protocol": "ThetaBench/advisors-0.9",
        "models": MODELS,
        "agents": identity(agents),
        "episodes": identity(env.replay),
        "source": {n: sha(HERE / f"{n}.py") for n in ("scorer", "panel")},
        "limits": {
            "calls": MAX_CALLS,
            "prompts_per_call": 2,
            "tokens_per_prompt": MAX_TOKENS,
            "queries": 2,
            "interventions": 2,
        },
        "device": "cpu",
        "threads": 2,
        "dtype": "float32",
        "methods": [*BASELINES, *LANG],
        "orders": [list(o) for o in ORDERS],
    }


def episode(name, env, i, agents, scorer=None, record=None):
    lang = name in LANG
    x, _ = env.reset(options={"index": i})
    steps = []
    while True:
        require(len(steps) < MAX_CALLS, "Call cap")
        old = record["steps"][len(steps)] if record else None
        start = perf_counter_ns()
        if lang:
            texts = prompts(x)
            logs = old["inference"] if old else scorer(texts)
            a, singles, eligible = choose(x, logs, name.endswith("-hybrid"), agents)
            row = {
                "prompt": identity(texts),
                "inference": logs,
                "orders": singles,
                "eligible": eligible,
            }
        else:
            a = decide(name, x.copy(), agents)
            row = {}
        elapsed = old["ns"] if old else perf_counter_ns() - start
        require(type(elapsed) is int and elapsed > 0, "Missing latency")
        steps.append({**row, "ns": elapsed, "action": a, "input": identity(x.tolist())})
        x, _, d, _, info = env.step(a)
        if d:
            break
    result = {"steps": steps, "terminal": info}
    if record is not None:
        require(record == result, "Order, input, action or outcome changed")
    return result


def summarize(data):
    out = {}
    values = {}
    for name in (*BASELINES, *LANG):
        rows = data[name]
        finals = [e["terminal"] for e in rows]
        n = len(rows)
        require(n == 12, "Dev grid changed")
        x = np.array([f["correct"] for f in finals]) * 100 / 4167
        values[name] = x.reshape(-1, 2).mean(1)
        steps = [s for r in rows for s in r["steps"]]
        ns = [s["ns"] / 1e6 for s in steps]
        ll = [s for s in steps if "inference" in s]
        out[name] = {
            "accuracy": float(x.mean()),
            "clean": float(x[::2].mean()),
            "fault": float(x[1::2].mean()),
            "alarms": sum(int(f["intervened"]) for f in finals[::2]),
            "refused": sum(f["refused"] for f in finals),
            "stops": sum(int(f["early_stop"]) for f in finals),
            "queries": sum(len(f["inspected"]) for f in finals),
            "updates": sum(f["updates"] for f in finals) / n,
            "interventions": sum(len(f["interventions"]) for f in finals),
            "decisions": len(steps),
            "inferences": len(ll),
            "prompts": len(ll) * 2,
            "tokens": sum(sum(s["inference"]["tokens"]) for s in ll),
            "ms_per_episode": sum(ns) / n,
            "p50_ms": float(np.median(ns)),
            "p95_ms": float(np.quantile(ns, 0.95)),
            "order_changes": sum(s["orders"][0] != s["orders"][1] for s in ll),
            "vs_undo": paired(values[name] - values["undo"]) if "undo" in values else None,
        }
    for k in ("keep", "probe"):
        out[k]["vs_undo"] = paired(values[k] - values["undo"])
    return {
        "metrics": out,
        "hybrid_gain": {m: paired(values[m + "-hybrid"] - values[m + "-direct"]) for m in MODELS},
    }


def run(public=PUBLIC, dev=DEV, fit=None, folder=None):
    env = Control(split="dev", public=dev)
    agents = load_agents(dev)
    cfg = spec(env, agents)
    target = public / "protocol.json"
    if fit:
        once(target, cfg)
    require(load(target) == cfg, "Protocol mismatch")
    results = {}
    for m in ("baseline", *MODELS):
        if fit and m != fit:
            continue
        path = public / f"{m}.json"
        names = BASELINES if m == "baseline" else tuple(n for n in LANG if n.startswith(m + "-"))
        if fit and not path.exists():
            call = load_model(m, folder) if m != "baseline" else None
            if call:
                call(prompts(env.reset(options={"index": 0})[0]))
            data = {}
            for name in names:
                data[name] = []
                for i in range(len(env.tasks)):
                    entry = episode(name, env, i, agents, call)
                    data[name].append(entry)
                    print(
                        name,
                        i,
                        len(entry["steps"]),
                        sum(s["ns"] for s in entry["steps"]) // 1000000,
                        "ms",
                        flush=True,
                    )
            once(path, {"cfg": identity(cfg), "id": identity(data), "data": data})
        obj = load(path)
        data = obj["data"]
        require(
            obj["cfg"] == identity(cfg)
            and obj["id"] == identity(data)
            and list(data) == list(names),
            "Panel binding",
        )
        for name in names:
            require(len(data[name]) == len(env.tasks), "Incomplete cohort")
            for i, record in enumerate(data[name]):
                episode(name, env, i, agents, record=record)
        results.update(data)
    env.close()
    if not fit:
        return summarize(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", choices=("baseline", *MODELS))
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, default=PUBLIC)
    p.add_argument("--dev", type=Path, default=DEV)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = run(a.out, a.dev, a.fit, a.model)
    if result:
        f = a.out / "comparison.json"
        if a.write:
            once(f, result)
        require(load(f) == result, "Incorrect language comparison")
        for name, v in result["metrics"].items():
            print(name, round(v["accuracy"], 3), v["alarms"], v["decisions"], v["order_changes"])
