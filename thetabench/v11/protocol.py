"""Pre-registered multi-architecture study of multi-action diagnosis and moment telemetry."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
import random
from typing import Any

from ..protocol import ROOT, identity, require, sha
from .calibrate import ARCHS
from .learn import NAMES
from .spec import HERE, PROTOCOL, STEPS, TOOLS, CaseSpec, case

PRIVATE: Path = ROOT / "results/tb11/judge"
MODES: tuple[str, ...] = (
    "clean",
    "poison",
    "surge_lr",
    "surge_grad",
    "silent",
    "moment",
    "compound",
)
PROBES: tuple[str, ...] = MODES[:-1]
COUNT: int = 24


def grid() -> list[CaseSpec]:
    return [
        case(
            16000 + i,
            ["ok"] * 6,
            arch=ARCHS[i % len(ARCHS)],
            optimizer="adamw" if (i // 4) % 3 == 1 else "adam",
            steps=STEPS,
        )
        for i in range(COUNT)
    ]


def schedules(c: CaseSpec, secret: str) -> tuple[int, dict[str, list[str]]]:
    rng = random.Random(identity([secret, c["seed"]]))
    # Sample primary stage i from 0..4 so persistent surges always affect subsequent stages.
    i = rng.randrange(5)
    rest = [s for s in range(6) if s != i]
    j, k = rng.sample(rest, 2)
    lead = rng.choice(("poison", "surge_lr", "surge_grad"))
    hidden_pair = rng.sample(("silent", "moment"), 2)

    def inject(mapping: dict[int, str]) -> list[str]:
        out = ["ok"] * 6
        for slot, ev in mapping.items():
            out[slot] = ev
        return out

    return i, {
        "clean": inject({}),
        "poison": inject({i: "poison"}),
        "surge_lr": inject({i: "surge_lr"}),
        "surge_grad": inject({i: "surge_grad"}),
        "silent": inject({i: "silent"}),
        "moment": inject({i: "moment"}),
        "compound": inject({i: lead, j: hidden_pair[0], k: hidden_pair[1]}),
    }


def spec(public: Path, device: str, key_id: str) -> dict[str, Any]:
    require(device in ("cpu", "mps", "cuda"), "Unsupported device")
    return {
        "version": "1.1.0",
        "protocol": PROTOCOL,
        "device": device,
        "key_id": key_id,
        "runtime": {p: version(p) for p in ("numpy", "torch", "safetensors", "pyarrow")},
        "previous": sha(ROOT / "thetabench/v10/manifest.sha256"),
        "source": {
            k: sha(HERE / (k + ".py"))
            for k in (
                "spec",
                "telemetry",
                "engine",
                "calibrate",
                "env",
                "trees",
                "learn",
                "protocol",
                "stats",
                "branches",
                "judge",
            )
        },
        "inputs": {k: sha(public / (k + ".json")) for k in ("agents", "calibration")},
        "models": grid(),
        "modes": list(MODES),
        "controllers": list(NAMES),
        "tools": list(TOOLS),
        "rules": (
            "CIFAR-10 across MLP, CNN, GroupNorm ResNet and Pre-LN PatchTransformer (Adam/AdamW). "
            "2144 clean prefix updates, six stages of 48+16 and tail of 32 (2560 total updates). "
            "At most two paid inspections (aligned weight + optimizer-moment telemetry) and two interventions."
        ),
        "primary": (
            "active_forest achieves <=10% healthy intervention rate AND lower 95% paired bootstrap "
            "bounds strictly above zero against keep, free_probe, AND weight_undo."
        ),
        "statistics": (
            "24 independent initializations (6 per architecture), 7 matched scenarios per seed (168 tasks). "
            "50000 cluster bootstrap resamples (seed 401) and 100000 two-sided sign flips (seed 61401)."
        ),
        "isolation": (
            "All controllers, active query choices, remedies and terminal parameters are committed "
            "to lock.json before reading CIFAR-10 test labels."
        ),
    }
