"""Small independent reader. Imports NumPy but no ThetaBench implementation or training framework."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
TOOLS = (0, 1, 3, 4, 5, 6, 7)


def ensure(ok):
    if not ok:
        raise ValueError("Review failed. Check the file, protocol version and observation log.")


def data(v, key):
    return json.loads((BASE / f"thetabench/v{v}/data/{key}.json").read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def close(a, b):
    ensure(math.isclose(a, b, abs_tol=1e-9, rel_tol=0))


def stop(path):
    return len(path) == 6 or sum(a in "13456" for a in path) == 2 or path.endswith("7")


def validate(tree):
    seen = 0
    todo = [""]
    while todo:
        p = todo.pop()
        seen += 1
        if stop(p):
            r = tree["ends"]["s" + p]
            spent = 4704 + 64 * len(p) if p[-1] == "7" else 5120
            ensure(
                r["updates"] == spent
                and r["retained"] == spent - 16 * p.count("1") - 64 * p.count("6")
                and 0 <= r["correct"] <= 4167
            )
        else:
            obs = tree["nodes"]["s" + p]
            ensure(len(obs) == 18 and np.isfinite(obs).all())
            todo.extend(p + str(a) for a in TOOLS)
    ensure(seen == 568 and len(tree["nodes"]) == 81 and len(tree["ends"]) == 487)


def trace(tree, entry):
    c = tree["case"]
    path = ""
    queries = []
    changes = []
    refused = 0
    for step in entry["steps"]:
        t = len(path)
        ensure(not stop(path))
        z = tree["nodes"]["s" + path]
        paid = t in queries
        features = [
            t,
            (4768 + 64 * t) / 5120,
            2 - len(queries),
            2 - len(changes),
            int(paid),
            *z[:14],
            *(z[14:] if paid else [0] * 4),
            1,
            0,
            0,
            0,
            0,
            0,
            int(c["optimizer"] == "adam"),
            int(c["optimizer"] == "adamw"),
            0,
            1,
            int(path[-1]) + 1 if path else 0,
            changes[-1] + 1 if changes else 0,
            refused,
        ]
        ensure(digest(np.asarray(features, "float32").tolist()) == step["input"])
        a = step["action"]
        if "inference" in step:
            preds = step["inference"]["logits"]
            first, second = preds[0], preds[1][::-1]
            allowed = step["eligible"]
            ensure([max(allowed, key=z.__getitem__) for z in (first, second)] == step["orders"])
            ensure(max(allowed, key=lambda i: first[i] + second[i]) == a)
        if a == 2:
            if not paid and len(queries) < 2:
                queries.append(t)
                continue
            refused += 1
            a = 0
        ensure(a in TOOLS)
        if a not in (0, 7):
            changes.append(t)
        path += str(a)
    r = entry["terminal"]
    outcome = tree["ends"]["s" + path]
    ensure(stop(path) and all(r[k] == v for k, v in outcome.items()))
    ensure(
        r["path"] == list(map(int, path))
        and r["refused"] == refused
        and r["inspected"] == queries
        and r["interventions"] == changes
    )
    ensure(r["intervened"] == bool(changes or path[-1] == "7"))
    return outcome["correct"]


def public():
    dev = []
    for split, n in (("train", 16), ("dev", 12)):
        for i in range(n):
            obj = data(8, f"{split}-{i:02d}")
            tree = obj["tree"]
            ensure(digest(tree) == obj["id"])
            validate(tree)
            if split == "dev":
                dev.append(tree)
    comparison = data(9, "comparison")["metrics"]
    count = 0
    for name in ("baseline", "smol", "qwen"):
        suite = data(9, name)
        ensure(digest(suite["data"]) == suite["id"])
        for policy, logs in suite["data"].items():
            totals = [trace(tree, log) for tree, log in zip(dev, logs, strict=True)]
            close(sum(totals) * 100 / (12 * 4167), comparison[policy]["accuracy"])
            ensure(
                sum(r["terminal"]["intervened"] for r in logs[::2]) == comparison[policy]["alarms"]
            )
            count += len(totals)
    ensure(count == 144)
    return count


def study():
    b = data(8, "leaderboard")
    ensure(digest(data(8, "registration")) == b["registered"])
    agents = b["policies"]
    values = np.array([agents[k]["seeds"] for k in ("gated801", "gated802", "keep")])
    ensure(values.shape == (3, 24))
    delta = (values[0] + values[1]) / 2 - values[2]
    d = b["contrasts"]["keep"]
    close(float(delta.mean()), d["mean"])
    rng = np.random.default_rng(401)
    means = delta[rng.integers(0, 24, (50000, 24))].mean(1)
    bounds = np.percentile(means, [2.5, 97.5])
    for x, y in zip(bounds, d["interval"], strict=True):
        close(x, y)
    signs = np.random.default_rng(61401).integers(0, 2, (100000, 24), dtype=np.int8) * 2 - 1
    p = (
        1 + np.count_nonzero(np.abs((delta * signs).mean(1)) >= abs(delta.mean()) - 1e-12)
    ) / 100001
    close(p, d["p"])
    passed = max(sum(agents[k]["health"]) for k in ("gated801", "gated802")) / 24 <= 0.1
    ensure(b["success"] == bool(passed and bounds[0] > 0))
    return {
        "gain_pp": float(delta.mean()),
        "interval": bounds.tolist(),
        "p": p,
        "passes": b["success"],
    }


def receipts():
    a, b = data(10, "trial")["rounds"]
    ensure(a["rules"]["commitment"] != b["rules"]["commitment"])
    for r in (a, b):
        candidates = []
        for name, entry in r["entries"].items():
            v = entry["result"]
            blob = (BASE / f"thetabench/v10/examples/{name}.wasm").read_bytes()
            ensure(hashlib.sha256(blob).hexdigest() == v["policy"])
            ensure(entry["id"] == digest(v) and v["commitment"] == r["rules"]["commitment"])
            if v["metrics"]["healthy_pct"] <= 10:
                candidates.append((-v["metrics"]["accuracy"], v["policy"], entry["id"]))
        ensure(min(candidates)[2] == r["leaderboard"]["entries"][0]["receipt"])
    return 2


if __name__ == "__main__":
    print(json.dumps({"episodes": public(), "primary": study(), "rounds": receipts()}, indent=2))
