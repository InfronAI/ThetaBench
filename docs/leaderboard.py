"""Render the static reference leaderboard from committed public results."""

import json
import sys
from pathlib import Path
from html import escape

DOCS = Path(__file__).resolve().parent
DATA = DOCS.parent / "thetabench"


def read(version, name):
    return json.loads((DATA / version / "data" / f"{name}.json").read_bytes())


names = {
    "active_forest": "Active forest", "fixed_forest": "Fixed forest",
    "weight_undo": "Weight-based undo", "free_probe": "Free probe and undo",
    "telemetry_undo": "Full inspection and undo",
    "keep": "Always continue",
    "probe": "Loss-triggered undo",
    "undo": "Fixed inspections and undo",
    "fixed": "Fixed inspections and undo",
    "ridge": "Ridge",
    "gated": "Gated PPO",
    "ppo": "PPO",
    "dual": "Dual PPO",
    "dqn": "DQN",
    "stop": "Immediate stop",
}
tables = []


def section(title, note, data, formal=False):
    rows = []
    for name, row in data.items():
        rows.append(
            (
                row["pass" if formal else "eligible"],
                row["accuracy"],
                names[name],
                row["rate" if formal else "healthy_pct"],
            )
        )
    rows.sort(key=lambda x: (not x[0], -x[1]))
    content = "".join(
        f'<tr><th scope="row">{escape(name)}</th><td>{score:.3f}%</td><td>{rate:.2f}%</td>'
        f'<td class="{"ok" if passes else "over"}">{"Eligible" if passes else "Over limit"}</td></tr>'
        for passes, score, name, rate in rows
    )
    tables.append(f"""<section><h2>{escape(title)}</h2><p>{escape(note)}</p>
<div><table><thead><tr><th>Policy</th><th>Accuracy</th><th>Healthy interventions</th><th>Constraint</th></tr></thead>
<tbody>{content}</tbody></table></div></section>""")


section(
    "Formal study",
    "Test accuracy on 24 model initializations across seven scenarios each. Every policy seed must meet the limit.",
    read("v11", "leaderboard")["groups"],
    True,
)
section(
    "Public practice",
    "Validation accuracy on six pairs of public MLP runs.",
    read("v11", "practice"),
)
for trial in read("v11", "trial")["rounds"]:
    section(
        "Mock round · " + trial["rules"]["season"].title(),
        "Validation accuracy on a separate private set of 20 CIFAR-10 and CIFAR-100 runs.",
        {name: obj["result"]["metrics"] for name, obj in trial["entries"].items()},
    )
page = (
    """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ThetaBench · Reference leaderboard</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fc;color:#112a43;font:16px/1.55 system-ui,sans-serif}
main{max-width:940px;margin:auto;padding:32px 18px}header{background:#112a43;color:white;padding:30px;border-radius:20px}
h1{font-size:clamp(26px,5vw,43px);line-height:1.15;letter-spacing:-1px;margin:15px 0}
header p{max-width:690px;color:#d7e4ff}a{color:#91edda}small{letter-spacing:2px;font-weight:700}
section{background:white;border-radius:18px;padding:21px 26px;margin:18px 0;border:1px solid #dbe3ef}
h2{margin:0}section p{margin:.3em 0 1em;color:#506980}div{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-top:1px solid #dfe7ef;padding:10px 6px;white-space:nowrap}th:first-child{text-align:left}
thead th{font-weight:500;color:#506980;font-size:14px}.ok{color:#007665}.over{color:#a74422}
footer a{color:#2653b4}img{width:100%;margin-top:16px}@media(max-width:600px){main{padding:14px 8px}section,header{padding:16px}td,th{font-size:14px}}
</style>
<main><header><small>THETABENCH · 1.1</small><h1>Reference leaderboard</h1>
<p>How often does a controller improve accuracy while leaving healthy training alone? The limit is 10% of healthy runs changed or stopped. Compare policies within each table.</p>
<a href="explore.html">Try a training run</a> · <a href="https://github.com/InfronAI/ThetaBench">Source and evidence</a> · <a href="https://github.com/InfronAI/ThetaBench/blob/main/docs/evaluation.md">Verify a policy</a></header>
<img src="principle.svg" alt="Matched clean and disturbed runs are scored after decisions are locked.">
"""
    + "\n".join(tables)
    + """
<footer>Archived reference policies only. Public submissions are closed. <a href="https://github.com/InfronAI/ThetaGym">Train a policy with ThetaGym</a></footer>
</main></html>
"""
)
target = DOCS / "index.html"
if "--check" in sys.argv:
    if target.read_text() != page:
        raise SystemExit("Stale leaderboard. Run python docs/leaderboard.py")
else:
    target.write_text(page)
