"""Zero-framework third-party audit for ThetaBench 1.1 (imports only Python stdlib + NumPy)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

BASE: Path = Path(__file__).resolve().parent
TOOLS: tuple[int, ...] = (0, 1, 3, 4, 5, 6, 7)
STEPS: int = 2560


def ensure(ok: bool, msg: str = "ThetaBench 1.1 independent review assertion failed") -> None:
    if not ok:
        raise ValueError(msg)


def read_json(rel: str) -> Any:
    return json.loads((BASE / rel).read_bytes())


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def close(a: float, b: float) -> None:
    ensure(math.isclose(a, b, abs_tol=1e-8, rel_tol=0.0), f"Float mismatch: {a} != {b}")


def is_done(path: str) -> bool:
    return len(path) == 6 or sum(c in "13456" for c in path) == 2 or path.endswith("7")


def validate_tree(tree: dict[str, Any]) -> None:
    seen = 0
    todo = [""]
    while todo:
        p = todo.pop()
        seen += 1
        if is_done(p):
            r = tree["ends"]["s" + p]
            spent = 2144 + 64 * len(p) if p.endswith("7") else STEPS
            ensure(
                r["updates"] == spent
                and r["retained"] == spent - 16 * p.count("1") - 64 * p.count("6")
                and 0 <= r["correct"] <= 4167,
                "Terminal update/retention conservation violated",
            )
        else:
            obs = tree["nodes"]["s" + p]
            ensure(
                len(obs) == 24 and bool(np.isfinite(obs).all()),
                "Malformed 24-field node telemetry",
            )
            todo.extend(p + str(a) for a in TOOLS)
    ensure(seen == 568 and len(tree["nodes"]) == 81 and len(tree["ends"]) == 487, "Incomplete tree")


def verify_public_trees() -> int:
    count = 0
    for split, n in (("train", 20), ("dev", 12)):
        trees: list[dict[str, Any]] = []
        for i in range(n):
            obj = read_json(f"thetabench/v11/data/{split}-{i:02d}.json")
            tree = obj["tree"]
            ensure(digest(tree) == obj["id"], f"Tree digest mismatch: {split}-{i:02d}")
            validate_tree(tree)
            trees.append(tree)
            count += 1
        # Verify twin zero-leakage invariants on silent and moment faults
        for clean_t, fault_t in zip(trees[::2], trees[1::2], strict=True):
            ensure(clean_t["case"]["seed"] == fault_t["case"]["seed"], "Unpaired public seeds")
            for stage, ev in enumerate(fault_t["case"]["events"]):
                k = "s" + "0" * stage
                if ev == "silent":
                    ensure(
                        clean_t["nodes"][k][:16] == fault_t["nodes"][k][:16],
                        "Free probe leaked silent rescale",
                    )
                elif ev == "moment":
                    ensure(
                        clean_t["nodes"][k][:20] == fault_t["nodes"][k][:20],
                        "Free probe or weight drift leaked moment corruption",
                    )
                if ev != "ok":
                    break
                ensure(clean_t["nodes"][k] == fault_t["nodes"][k], "Clean prefix diverged")
    return count


def paired_check(delta: np.ndarray, expected: dict[str, Any]) -> dict[str, Any]:
    close(float(delta.mean()), expected["mean"])
    rng = np.random.default_rng(401)
    means = delta[rng.integers(0, len(delta), (50000, len(delta)))].mean(1)
    bounds = np.percentile(means, [2.5, 97.5])
    for x, y in zip(bounds, expected["interval"], strict=True):
        close(float(x), float(y))
    signs = np.random.default_rng(61401).integers(0, 2, (100000, len(delta)), dtype=np.int8) * 2 - 1
    p = (
        1 + int(np.count_nonzero(np.abs((delta * signs).mean(1)) >= abs(delta.mean()) - 1e-12))
    ) / 100001.0
    close(p, float(expected["p"]))
    return {"gain_pp": float(delta.mean()), "interval": bounds.tolist(), "p": p}


def verify_formal_study() -> dict[str, Any]:
    b = read_json("thetabench/v11/data/leaderboard.json")
    reg = read_json("thetabench/v11/data/registration.json")
    ensure(digest(reg) == b["registered"], "Registration commitment mismatch")
    policies = b["policies"]
    af = np.asarray(policies["active_forest"]["seeds"], dtype=np.float64)
    ensure(af.shape == (24,), "Expected 24 formal seed clusters")

    results: dict[str, Any] = {}
    for target in ("keep", "free_probe", "weight_undo"):
        base = np.asarray(policies[target]["seeds"], dtype=np.float64)
        results[target] = paired_check(af - base, b["contrasts"][target])

    # Verify 3-rung causal ablation chain
    tu = np.asarray(policies["telemetry_undo"]["seeds"], dtype=np.float64)
    wu = np.asarray(policies["weight_undo"]["seeds"], dtype=np.float64)
    ff = np.asarray(policies["fixed_forest"]["seeds"], dtype=np.float64)
    paired_check(tu - wu, b["ablations"]["moment_telemetry_gain"])
    paired_check(ff - tu, b["ablations"]["multi_action_remedy_gain"])
    paired_check(af - ff, b["ablations"]["active_query_timing_gain"])

    healthy_rate = sum(int(h) for h in policies["active_forest"]["health"]) / 24.0
    passes = (
        healthy_rate <= 0.10
        and results["keep"]["interval"][0] > 0.0
        and results["free_probe"]["interval"][0] > 0.0
        and results["weight_undo"]["interval"][0] > 0.0
    )
    ensure(bool(b["success"]) == passes, "Pre-registered primary criterion mismatch")
    return {"contrasts": results, "healthy_pct": healthy_rate * 100.0, "passes": passes}


def verify_seasons() -> int:
    rounds = read_json("thetabench/v11/data/trial.json")["rounds"]
    ensure(len(rounds) == 2 and rounds[0]["rules"]["commitment"] != rounds[1]["rules"]["commitment"])
    for r in rounds:
        best_by_acct: dict[str, tuple[tuple[float, str], str]] = {}
        for name, entry in r["entries"].items():
            v = entry["result"]
            blob = (BASE / f"thetabench/v11/examples/{name}.wasm").read_bytes()
            ensure(hashlib.sha256(blob).hexdigest() == v["policy"], f"Wasm hash mismatch: {name}")
            ensure(
                entry["id"] == digest(v) and v["commitment"] == r["rules"]["commitment"],
                "Receipt binding mismatch",
            )
            if v["metrics"]["healthy_pct"] <= 10.0:
                acct = v["account"]
                sk = (-float(v["metrics"]["accuracy"]), str(v["policy"]))
                if acct not in best_by_acct or sk < best_by_acct[acct][0]:
                    best_by_acct[acct] = (sk, str(entry["id"]))
        expected_top = min(best_by_acct.values(), key=lambda item: item[0])[1]
        ensure(r["leaderboard"]["entries"][0]["receipt"] == expected_top, "Top receipt mismatch")
    return len(rounds)


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "public_trees": verify_public_trees(),
                "primary": verify_formal_study(),
                "rounds": verify_seasons(),
            },
            indent=2,
        )
    )
