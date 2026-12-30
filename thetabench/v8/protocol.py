"""A paired, registered study of constrained control across four architectures."""

import random
from importlib.metadata import version

from ..longrun.spec import case
from ..protocol import ROOT, identity, require, sha
from .calibrate import ARCHS
from .learn import NAMES, TOOLS
from .trees import HERE

PRIVATE = ROOT / "results/tb8/judge"
MODES = ("clean", "visible", "silent", "moment", "compound")
PROBES = MODES[:-1]
COUNT = 24


def grid():
    return [case(13000 + i, ["ok"] * 6, ARCHS[i % 4]) for i in range(COUNT)]


def schedules(c, secret):
    rng = random.Random(identity([secret, c["seed"]]))
    i, j, k = rng.sample(range(6), 3)
    visible = rng.choice(("rate", "labels"))

    def inject(*kinds):
        out = ["ok"] * 6
        for t, v in zip((i, j, k), kinds, strict=False):
            out[t] = v
        return out

    return i, {
        "clean": inject(),
        "visible": inject(visible),
        "silent": inject("silent"),
        "moment": inject("moment"),
        "compound": inject(visible, "silent", "gradient"),
    }


def spec(public, device, key_id):
    require(device in ("cpu", "mps", "cuda"), "Bad device")
    return {
        "version": "0.8.0",
        "device": device,
        "key_id": key_id,
        "runtime": {p: version(p) for p in ("numpy", "torch", "safetensors", "pyarrow")},
        "previous": sha(ROOT / "thetabench/v7/manifest.sha256"),
        "source": {
            k: sha(HERE / (k + ".py"))
            for k in (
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
        "rules": "CIFAR-10. 4704 clean updates, six stages of 48+16 and tail of 32. Two queries and two interventions. Stop ends immediately and counts towards healthy burden. No score bonus for saved compute.",
        "primary": "Gated PPO (equal weight seeds 801/802) minus keep, final test accuracy in pp. Within each base seed average five matched scenarios. Success requires both individual policies to intervene on <=10% of clean tasks AND the lower 95% paired percentile bootstrap bound above zero.",
        "statistics": "24 independent initializations, 6 per architecture. Resample seed groups 50000 times. Auxiliary two-sided 100000 sign flips. Secondary analyses descriptive.",
        "secondary": "Raw vs dual vs gated PPO, DQN, loss-only, matched fixed-query undo and supervised policy. For clean, visible, silent and moment at the same random stage, change only one action, then keep. These action comparisons use an oracle intervention time and are not deployable agents.",
        "isolation": "All controllers, actions and terminal parameters committed before test read. Neither tasks nor private schedules are published.",
    }
