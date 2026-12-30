"""Disjoint multi-architecture healthy calibration for free, weight, and moment gates."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from ..judge import once
from ..protocol import identity, load, require, sha
from .spec import ARCHS, HERE, NODE_SIGNAL_LEN, PUBLIC, STAGES, CaseSpec, case
from .trees import source


def grid() -> list[CaseSpec]:
    return [
        case(15200 + i, ["ok"] * STAGES, arch=ARCHS[i % len(ARCHS)], optimizer="adamw" if i >= 12 else "adam")
        for i in range(16)
    ]


def gates(records: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Derive 7 conservative per-architecture thresholds from clean runs:
    [0] delta_loss, [1] grad_max_log1p,
    [2] body_rel_l2, [3] head_rel_l2,
    [4] moment_ratio_log1p, [5] second_drop_log1p, [6] step_pressure_log1p
    """
    limits: dict[str, list[float]] = {}
    specs = (
        (0.055, 6, 1.30),
        (2.40, 15, 1.30),
        (0.60, 18, 1.30),
        (0.45, 19, 1.30),
        (1.65, 21, 1.30),
        (2.00, 22, 1.30),
        (0.025, 23, 1.35),
    )
    for arch in ARCHS:
        arr = np.array(
            [s for row in records if row["case"]["arch"] == arch for s in row["states"]],
            dtype=np.float64,
        )
        require(
            arr.shape == (24, NODE_SIGNAL_LEN) and bool(np.isfinite(arr).all()),
            f"Malformed calibration matrix for {arch}",
        )
        limits[arch] = [
            round(max(floor, mult * float(arr[:, col].max())), 6) for floor, col, mult in specs
        ]
    return limits


def calibrate(work: Path, public: Path, device: str = "mps") -> None:
    from ..v7.engine import setup
    from .engine import DiagnoseEngine

    setup(device)
    records: list[dict[str, Any]] = []
    for c in grid():
        f = work / f"{c['seed']}.json"
        if not f.exists():
            engine = DiagnoseEngine(c, device, verify_permutation=True)
            states: list[list[float]] = []
            for t in range(STAGES):
                obs = engine.observe(t) if t == 0 else engine.transition((0,) * t)
                assert isinstance(obs, list)
                states.append([*obs, *engine.inspect(t)])
            once(f, {"case": c, "device": device, "states": states, "src": source()})
            del engine
        row = load(f)
        require(
            row["device"] == device and row["case"] == c and row["src"] == source(),
            "Stale calibration artifact",
        )
        records.append(row)
        print("Calibrated", c["seed"], c["arch"], flush=True)
    once(
        public / "calibration.json",
        {
            "rows": records,
            "gates": gates(records),
            "id": identity(records),
            "script": sha(HERE / "calibrate.py"),
        },
    )


def read(public: Path = PUBLIC) -> dict[str, list[float]]:
    doc = load(public / "calibration.json")
    rows = doc["rows"]
    require(
        doc["script"] == sha(HERE / "calibrate.py")
        and doc["id"] == identity(rows)
        and [r["case"] for r in rows] == grid()
        and all(r["src"] == source() for r in rows)
        and doc["gates"] == gates(rows),
        "Calibration integrity check failed",
    )
    return doc["gates"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    if a.work is not None:
        calibrate(a.work, a.public, a.device)
    print(read(a.public))
