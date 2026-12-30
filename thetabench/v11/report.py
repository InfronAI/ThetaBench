"""Build the standalone offline English dashboard docs/explore.html."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from records import staging

from ..protocol import ROOT, load, require
from .env import DiagnoseEnv
from .examples import EXAMPLES
from .image import HERE
from .learn import NAMES, decide, load_agents
from .spec import PUBLIC as V11
from .timing import run as timings
from .trees import rows
from .trial import verify as verify_receipts
from .verify import verify

PAGE: Path = ROOT / "docs/explore.html"
WEB: Path = HERE / "web"


def _dev_logs(public: Path) -> dict[str, list[list[int]]]:
    agents = load_agents(public)
    env = DiagnoseEnv(split="dev", public=public)
    logs: dict[str, list[list[int]]] = {name: [] for name in NAMES}
    for i in range(len(env.tasks)):
        for name in NAMES:
            x, _ = env.reset(options={"index": i})
            cmds: list[int] = []
            while True:
                a = decide(name, x.copy(), agents)
                cmds.append(a)
                x, _, d, _, _ = env.step(a)
                if d:
                    break
            logs[name].append(cmds)
    env.close()
    return logs


def render(v11: Path = V11, examples: Path = EXAMPLES) -> str:
    trial_doc: dict[str, Any] = load(v11 / "trial.json")
    verify_receipts(trial_doc, examples)
    data = {
        "formal": verify(v11),
        "cost": timings(v11),
        "logs": _dev_logs(v11),
        "tasks": rows("dev", v11),
        "trial": trial_doc,
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    text = (WEB / "index.html").read_text()
    return (
        text.replace("{{CSS}}", (WEB / "style.css").read_text())
        .replace("{{JS}}", (WEB / "app.js").read_text())
        .replace("{{DATA}}", payload)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PAGE)
    p.add_argument("--v11", type=Path, default=V11)
    p.add_argument("--examples", type=Path, default=EXAMPLES)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    text = render(a.v11, a.examples)
    if a.check:
        require(a.out.read_text() == text, "docs/explore.html differs from rendered output")
    else:
        with staging(a.out) as tmp:
            tmp.write_text(text)
    print("Verified v1.1 dashboard", a.out.name)
