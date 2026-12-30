"""Paired eight-action development trees. One CPU thread per independent builder."""

import argparse
import random
from pathlib import Path
from time import monotonic

from ..judge import once
from ..longrun.spec import HERE as ENGINE
from ..longrun.spec import case, validate
from ..protocol import identity, load, require, sha

HERE = Path(__file__).resolve().parent
PUBLIC = HERE / "data"
SPLITS = {"train": (12000, 8), "dev": (12100, 6)}
PATTERNS = (
    ("labels", "silent"),
    ("rate", "gradient"),
    ("silent",),
    ("labels", "input", "silent"),
    ("gradient",),
    ("moment", "labels"),
    ("rate", "silent"),
    ("moment", "input", "gradient"),
)


def pair(seed, pattern, rng, optimizer="adam"):
    events = ["ok"] * 6
    for i, e in zip(rng.sample(range(6), len(pattern)), pattern, strict=True):
        events[i] = e
    return [case(seed, ev, optimizer=optimizer) for ev in (["ok"] * 6, events)]


def tasks(split):
    require(split in SPLITS, "Only train/dev are public")
    start, n = SPLITS[split]
    return [
        c
        for j in range(n)
        for c in pair(
            start + j,
            PATTERNS[j],
            random.Random(5912 + start + j),
            "adamw" if j % 3 == 1 else "adam",
        )
    ]


def source():
    return {p.name: sha(p) for p in (ENGINE / "engine.py", ENGINE / "spec.py", HERE / "trees.py")}


def read(path, c):
    o = load(path)
    require(
        o["source"] == source() and o["tree"]["case"] == c and identity(o["tree"]) == o["id"],
        "Wrong tree",
    )
    return validate(o["tree"])


def generate(path, c):
    from records import exclusive

    from ..longrun.engine import materialize

    with exclusive(path.with_suffix(".lock")):
        if not path.exists():
            t = monotonic()
            tree = materialize(c, "cpu")
            once(path, {"tree": tree, "source": source(), "id": identity(tree)})
            print(path.name, round(monotonic() - t, 2), "s", flush=True)
        read(path, c)


def rows(split, public=PUBLIC):
    return [read(public / f"{split}-{i:02d}.json", c) for i, c in enumerate(tasks(split))]


def build(public=PUBLIC, worker=0, workers=1):
    import torch

    torch.set_num_threads(1)
    require(0 <= worker < workers, "Worker index out of range")
    for split in SPLITS:
        for i, c in enumerate(tasks(split)):
            if i % workers == worker:
                generate(public / f"{split}-{i:02d}.json", c)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, default=PUBLIC)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    build(a.public, a.worker, a.workers)
