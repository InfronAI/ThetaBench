"""Paired eight-action public trees for ThetaBench 1.1 across multi-pathology schedules."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from time import monotonic
from typing import Any

from ..judge import once
from ..protocol import identity, load, require, sha
from .spec import HERE, PUBLIC, CaseSpec, case, validate

SPLITS: dict[str, tuple[int, int]] = {"train": (15000, 10), "dev": (15100, 6)}

PATTERNS: tuple[tuple[str, ...], ...] = (
    ("poison", "silent"),
    ("surge_lr",),
    ("moment", "poison"),
    ("surge_grad",),
    ("silent", "moment"),
    ("surge_lr", "silent"),
    ("surge_grad", "poison"),
    ("moment",),
    ("poison", "surge_lr"),
    ("silent", "surge_grad"),
)


def pair(seed: int, pattern: tuple[str, ...], rng: random.Random, optimizer: str = "adam") -> list[CaseSpec]:
    events = ["ok"] * 6
    # Place persistent surges in stages 0..4 so downstream persistence affects remaining stages.
    slots = rng.sample(range(5), len(pattern)) if any(p.startswith("surge_") for p in pattern) else rng.sample(range(6), len(pattern))
    for idx, ev in zip(slots, pattern, strict=True):
        events[idx] = ev
    return [
        case(seed, ["ok"] * 6, arch="mlp", optimizer=optimizer),
        case(seed, events, arch="mlp", optimizer=optimizer),
    ]


def tasks(split: str) -> list[CaseSpec]:
    require(split in SPLITS, "Only train and dev splits are publicly accessible")
    start, count = SPLITS[split]
    out: list[CaseSpec] = []
    for j in range(count):
        pat = PATTERNS[j % len(PATTERNS)]
        opt = "adamw" if j % 4 == 1 else "adam"
        out.extend(pair(start + j, pat, random.Random(7919 + start + j), opt))
    return out


def source() -> dict[str, str]:
    return {
        name: sha(HERE / name)
        for name in ("spec.py", "telemetry.py", "engine.py", "trees.py")
    }


def read(path: Path, expected_case: CaseSpec) -> dict[str, Any]:
    obj = load(path)
    require(
        obj["source"] == source()
        and obj["tree"]["case"] == expected_case
        and identity(obj["tree"]) == obj["id"],
        f"Tree integrity mismatch: {path}",
    )
    return validate(obj["tree"])


def generate(path: Path, c: CaseSpec) -> None:
    from records import exclusive

    from .engine import materialize

    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(path.with_suffix(".lock")):
        if not path.exists():
            t0 = monotonic()
            tree = materialize(c, "cpu")
            once(path, {"tree": tree, "source": source(), "id": identity(tree)})
            print(path.name, round(monotonic() - t0, 2), "s", flush=True)
        read(path, c)


def rows(split: str, public: Path = PUBLIC) -> list[dict[str, Any]]:
    return [read(public / f"{split}-{i:02d}.json", c) for i, c in enumerate(tasks(split))]


def build(public: Path = PUBLIC, worker: int = 0, workers: int = 1) -> None:
    import torch

    torch.set_num_threads(1)
    require(0 <= worker < workers, "Worker shard index out of range")
    jobs = [
        (public / f"{split}-{i:02d}.json", c)
        for split in SPLITS
        for i, c in enumerate(tasks(split))
    ]
    for idx, (path, c) in enumerate(jobs):
        if idx % workers == worker:
            generate(path, c)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, default=PUBLIC)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    build(a.public, a.worker, a.workers)
