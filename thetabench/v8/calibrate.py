"""Disjoint clean calibrations. Freeze a conservative fault gate by architecture."""

import argparse
from pathlib import Path

import numpy as np

from ..judge import once
from ..longrun.spec import case
from ..protocol import identity, load, require, sha
from .trees import HERE, PUBLIC, source

ARCHS = ("mlp", "cnn", "resnet", "transformer")


def grid():
    return [case(12200 + i, ["ok"] * 6, ARCHS[i % 4]) for i in range(16)]


def gates(rows):
    limits = {}
    for arch in ARCHS:
        a = np.array(
            [s for row in rows if row["case"]["arch"] == arch for s in row["states"]], np.float32
        )
        require(a.shape == (24, 18) and np.isfinite(a).all(), "Bad calibration")
        limits[arch] = [
            max(floor, 1.25 * float(a[:, i].max()))
            for floor, i in ((0.05, 6), (0.75, 16), (0.5, 17))
        ]
    return limits


def calibrate(work, public, device):
    from ..longrun.engine import Engine
    from ..v7.engine import setup

    setup(device)
    records = []
    for c in grid():
        f = work / f"{c['seed']}.json"
        if not f.exists():
            engine = Engine(c, device)
            states = [[*engine.observe(t), *engine.inspect()] for t in range(6)]
            once(f, {"case": c, "device": device, "states": states, "src": source()})
            del engine
        row = load(f)
        require(
            row["device"] == device and row["case"] == c and row["src"] == source(),
            "Stale calibration",
        )
        records.append(row)
        print(c["seed"], c["arch"], flush=True)
    once(
        public / "calibration.json",
        {
            "rows": records,
            "gates": gates(records),
            "id": identity(records),
            "script": sha(HERE / "calibrate.py"),
        },
    )


def read(public=PUBLIC):
    doc = load(public / "calibration.json")
    r = doc["rows"]
    require(
        doc["script"] == sha(HERE / "calibrate.py")
        and doc["id"] == identity(r)
        and [j["case"] for j in r] == grid()
        and all(j["src"] == source() for j in r)
        and doc["gates"] == gates(r),
        "Changed gate",
    )
    return doc["gates"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    if a.work:
        calibrate(a.work, a.public, a.device)
    print(read(a.public))
