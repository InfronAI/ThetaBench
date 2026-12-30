"""Owner-only rotating paired validation cohorts. No submission code runs here."""

import argparse
import fcntl
import os
import random
import re
import secrets
from contextlib import contextmanager
from pathlib import Path

from ..judge import once
from ..protocol import ROOT, identity, load, require, sha
from ..v8.trees import PATTERNS, generate, pair, read, source

HOME = ROOT / "results/tb10"
PROTOCOL = "ThetaBench/Control-1.0"
N = 8


@contextmanager
def exclusive(path):
    # Building shards can overlap briefly at registration and final sealing.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def directory(root, name):
    require(isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name), "Bad season")
    return root / "seasons" / name


def create(root, name):
    folder = directory(root, name)
    with exclusive(root / ".create.lock"):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        f = folder / "grid.json"
        if not f.exists():
            require(not any(folder.iterdir()), "Partial season")
            used = {
                c["seed"] for p in (root / "seasons").glob("*/grid.json") for c in load(p)["cases"]
            }
            seeds = []
            while len(seeds) < N:
                i = 1_000_000 + secrets.randbelow(1_000_000_000)
                if i not in used and i not in seeds:
                    seeds.append(i)
            rng = random.Random(secrets.randbits(256))
            grid = [
                c
                for j, kind in enumerate(rng.sample(PATTERNS, N))
                for c in pair(seeds[j], kind, rng, "adamw" if j % 3 == 1 else "adam")
            ]
            once(f, {"season": name, "protocol": PROTOCOL, "source": source(), "cases": grid})
        grid = load(f)
        require(
            grid["season"] == name
            and grid["protocol"] == PROTOCOL
            and grid["source"] == source()
            and len(grid["cases"]) == 2 * N,
            "Wrong season",
        )
        return grid["cases"]


def files(folder):
    return [folder / f"episode-{i:02d}.json" for i in range(2 * N)]


def seal(folder):
    return identity([sha(folder / "grid.json"), *[sha(f) for f in files(folder)]])


def load_season(root, name):
    folder = directory(root, name)
    require(load(folder / "seal.json") == seal(folder), "Private season was modified")
    grid = load(folder / "grid.json")
    require(grid["protocol"] == PROTOCOL and grid["season"] == name, "Wrong version")
    return [read(f, c) for f, c in zip(files(folder), grid["cases"], strict=True)]


def build(root, name, worker=0, workers=1):
    import torch

    torch.set_num_threads(1)
    require(0 <= worker < workers, "Bad worker")
    folder = directory(root, name)
    grid = create(root, name)
    for i, (f, c) in enumerate(zip(files(folder), grid, strict=True)):
        if i % workers == worker:
            generate(f, c)
    with exclusive(root / ".create.lock"):
        if all(f.is_file() for f in files(folder)):
            once(folder / "seal.json", seal(folder))
            print("Sealed", name, len(load_season(root, name)), "episodes", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    for name in a.names:
        build(a.root, name, a.worker, a.workers)
