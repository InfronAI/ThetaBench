"""Validate the historical registration anchor and this distribution's shared code."""

from pathlib import Path
from ..protocol import ROOT, require, sha


def build():
    anchor = Path(__file__).with_name("manifest.sha256")
    require(
        sha(anchor) == "d67c1dbcb238e12424a80523b696630b10be8318ec80f6e6760ca077ab98888a",
        "Wrong historical anchor",
    )
    for line in (ROOT / "thetabench/runtime.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(sha(ROOT / name) == expected, f"Runtime changed: {name}")
