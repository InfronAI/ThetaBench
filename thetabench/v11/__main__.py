"""Read-only study summary, ablation chain report, and workspace progress status for v1.1."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..protocol import ROOT
from .protocol import COUNT
from .verify import verify


def status(work: Path | None) -> None:
    loc = work or ROOT / "results"
    private = loc / "tb11/judge"
    seasons_dir = loc / "tb11_seasons/seasons"
    pub = loc / "public/v11" if work else ROOT / "thetabench/v11/data"

    print(
        "Public v1.1 trees",
        sum(len(list(pub.glob(k + "-*.json"))) for k in ("train", "dev")),
        "/32",
    )
    print("Trained RL/Forest caches", len(list((loc / "tb11/learn").glob("*.json"))), "/9")
    for part in ("traces", "test"):
        print("Formal", part, len(list((private / part).glob("*.json"))), "/", COUNT)
    print("Decisions locked", (private / "lock.json").is_file())
    print("Sealed 20-episode seasons", len(list(seasons_dir.glob("*/seal.json"))))
    print("Concurrent HTTP+Docker trial", (pub / "trial.json").is_file())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--status", action="store_true")
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    if a.status:
        status(a.work)
        return
    if a.work is not None:
        p.error("--work requires --status")
    b = verify()
    print("ThetaBench 1.1 | Diagnose | CIFAR-10 test accuracy")
    print("Policy            Accuracy   Clean interventions   Queries   Retained updates")
    for name, row in b["groups"].items():
        print(f"{name:16s} {row['accuracy']:8.3f}% {row['rate']:15.2f}% {row['queries']:11.2f} {row['retained']:16.1f}")
    for name, row in b["contrasts"].items():
        lo, hi = row["interval"]
        print(f"Active forest vs {name} {row['mean']:+.3f} pp  95% CI [{lo:+.3f}, {hi:+.3f}]")
    for label, row in b["ablations"].items():
        print(f"{label} {row['mean']:+.3f} pp")
    print("Registered criteria met" if b["success"] else "Registered criteria missed")


if __name__ == "__main__":
    main()
