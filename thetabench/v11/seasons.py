"""Multi-dataset 20-episode rotating private seasons (10 healthy + 10 faulty pairs)."""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import fcntl
import os
from pathlib import Path
import random
import re
import secrets
from typing import Iterator

from ..judge import once
from ..protocol import ROOT, identity, load, require, sha
from .spec import PROTOCOL, CaseSpec, case
from .trees import PATTERNS, generate, read, source

HOME: Path = ROOT / "results/tb11_seasons"
# 10 pairs = 20 episodes (6 CIFAR-10 pairs + 4 CIFAR-100 pairs across Adam & AdamW):
# 1/10 = 10.0% <= 10.0% passes, fixing v1.0's 1/8 = 12.5% zero-tolerance discretization!
N: int = 10
SEASON_DATASETS: tuple[int, ...] = (10, 10, 100, 10, 10, 100, 10, 100, 10, 100)


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def directory(root: Path, name: str) -> Path:
    require(
        isinstance(name, str) and bool(re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name)),
        "Invalid season name",
    )
    return root / "seasons" / name


def _make_pair(
    seed: int, dataset: int, pattern: tuple[str, ...], rng: random.Random, optimizer: str
) -> list[CaseSpec]:
    events = ["ok"] * 6
    slots = (
        rng.sample(range(5), len(pattern))
        if any(p.startswith("surge_") for p in pattern)
        else rng.sample(range(6), len(pattern))
    )
    for idx, ev in zip(slots, pattern, strict=True):
        events[idx] = ev
    return [
        case(seed, ["ok"] * 6, arch="mlp", dataset=dataset, optimizer=optimizer),
        case(seed, events, arch="mlp", dataset=dataset, optimizer=optimizer),
    ]


def create(root: Path, name: str) -> list[CaseSpec]:
    folder = directory(root, name)
    with exclusive(root / ".create.lock"):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        f = folder / "grid.json"
        if not f.exists():
            require(not any(folder.iterdir()), "Partial season folder detected")
            used = {
                c["seed"]
                for p in (root / "seasons").glob("*/grid.json")
                for c in load(p)["cases"]
            }
            seeds: list[int] = []
            while len(seeds) < N:
                cand = 2_000_000 + secrets.randbelow(1_000_000_000)
                if cand not in used and cand not in seeds:
                    seeds.append(cand)
            rng = random.Random(secrets.randbits(256))
            chosen_patterns = rng.sample(list(PATTERNS), N)
            grid_cases = [
                c
                for j in range(N)
                for c in _make_pair(
                    seeds[j],
                    SEASON_DATASETS[j],
                    chosen_patterns[j],
                    rng,
                    "adamw" if j % 3 == 1 else "adam",
                )
            ]
            once(f, {"season": name, "protocol": PROTOCOL, "source": source(), "cases": grid_cases})
        grid_doc = load(f)
        require(
            grid_doc["season"] == name
            and grid_doc["protocol"] == PROTOCOL
            and grid_doc["source"] == source()
            and len(grid_doc["cases"]) == 2 * N,
            "Season grid metadata mismatch",
        )
        return grid_doc["cases"]


def files(folder: Path) -> list[Path]:
    return [folder / f"episode-{i:02d}.json" for i in range(2 * N)]


def seal(folder: Path) -> str:
    return identity([sha(folder / "grid.json"), *[sha(f) for f in files(folder)]])


def load_season(root: Path, name: str) -> list[dict[str, object]]:
    folder = directory(root, name)
    require(load(folder / "seal.json") == seal(folder), "Private season files were modified")
    grid_doc = load(folder / "grid.json")
    require(grid_doc["protocol"] == PROTOCOL and grid_doc["season"] == name, "Season version mismatch")
    return [read(f, c) for f, c in zip(files(folder), grid_doc["cases"], strict=True)]


def build(root: Path, name: str, worker: int = 0, workers: int = 1) -> None:
    import torch

    torch.set_num_threads(1)
    require(0 <= worker < workers, "Invalid worker shard index")
    folder = directory(root, name)
    grid_cases = create(root, name)
    for i, (f, c) in enumerate(zip(files(folder), grid_cases, strict=True)):
        if i % workers == worker:
            generate(f, c)
    with exclusive(root / ".create.lock"):
        if all(f.is_file() for f in files(folder)):
            if not (folder / "seal.json").exists():
                once(folder / "seal.json", seal(folder))
            print("Sealed v1.1 season", name, len(load_season(root, name)), "episodes", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    for s_name in a.names:
        build(a.root, s_name, a.worker, a.workers)
