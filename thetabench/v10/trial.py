"""Exercise real authenticated requests and season changes on disposable copies."""

import argparse
import shutil
import tempfile
import threading
from pathlib import Path

from ..judge import once
from ..protocol import identity, load, require, sha
from ..v8.trees import PUBLIC as DEV
from ..v8.trees import rows
from . import ledger
from .client import request
from .examples import EXAMPLES, NAMES
from .image import image_id
from .runner import HERE, WORKER, evaluate
from .seasons import HOME, PROTOCOL, N, directory
from .service import server

PUBLIC = HERE / "data"
SCENARIOS = (
    "anonymous",
    "bad_version",
    "duplicate",
    "invalid_module",
    "quota",
    "revoked",
    "expired",
    "old_round",
    "new_quota",
    "healthy_filter",
    "independent_accounts",
)


def run(root, names, examples=EXAMPLES):
    image = image_id()
    rounds = []
    codes = {}
    blobs = {k: (examples / (k + ".wasm")).read_bytes() for k in NAMES}
    with tempfile.TemporaryDirectory(prefix="theta-trial-") as work:
        d = Path(work)
        for name in names:
            shutil.copytree(directory(root, name), directory(d, name))
        credentials = {}
        for uid in ("reviewer", "second"):
            f = d / f"{uid}.txt"
            ledger.enroll(d, uid, f)
            credentials[uid] = f.read_text().strip()
        with server(d) as http:
            service = threading.Thread(target=http.serve_forever, daemon=True)
            service.start()

            def call(path, uid=None, body=None, season=None, expected=200, protocol=PROTOCOL):
                code, result = request(
                    http.server_port, path, credentials.get(uid), body, season, protocol
                )
                require(code == expected, f"Expected HTTP {expected}, got {code}")
                return result

            try:
                for j, name in enumerate(names):
                    ledger.activate(d, name, image, quota=3)
                    rules = call("rules")
                    require(
                        rules["season"] == name and not call("leaderboard")["entries"],
                        "Stale season",
                    )
                    test = blobs["keep"]
                    call("submissions", None, test, name, 401)
                    call("submissions", "reviewer", test, name, 409, "other")
                    require(call("me", "reviewer")["remaining"] == 3, "Version check spent quota")
                    if j:
                        call("submissions", "reviewer", test, names[j - 1], 409)
                    submissions = {}
                    for k in ("keep", "fixed", "dqn"):
                        entry = call("submissions", "reviewer", blobs[k], name)
                        require(
                            call("submissions", "reviewer", blobs[k], name) == entry,
                            "Duplicate not idempotent",
                        )
                        submissions[k] = entry
                    call("submissions", "reviewer", blobs["stop"], name, 429)
                    call("submissions", "second", b"bad", name, 422)
                    call("submissions", "second", b"bad", name, 422)
                    submissions["stop"] = call("submissions", "second", blobs["stop"], name)
                    require(
                        call("me", "second")["remaining"] == 1
                        and call("me", "reviewer")["remaining"] == 0,
                        "Wrong identity quotas",
                    )
                    board = call("leaderboard")
                    require(
                        len(board["entries"]) == 1 and board["entries"][0]["account"] == "reviewer",
                        "Bad eligibility or duplicates",
                    )
                    rounds.append({"rules": rules, "entries": submissions, "leaderboard": board})
                    print(
                        "HTTP audit",
                        name,
                        {
                            k: round(v["result"]["metrics"]["accuracy"], 3)
                            for k, v in submissions.items()
                        },
                        flush=True,
                    )
                if len(names) > 1:
                    ledger.revoke(d, "second")
                    call("me", "second", expected=401)
                    with ledger.transaction(d) as db:
                        db.execute("UPDATE seasons SET expires=0 WHERE active=1")
                    call("rules", expected=410)
                    codes = dict.fromkeys(SCENARIOS, True)
            finally:
                http.shutdown()
                service.join()
    return {"image": image, "worker": sha(WORKER), "rounds": rounds, "checks": codes}


def verify(doc, examples=EXAMPLES):
    require(
        doc["worker"] == sha(WORKER) and doc["checks"] == dict.fromkeys(SCENARIOS, True),
        "Missing test evidence",
    )
    rounds = doc["rounds"]
    require(
        len(rounds) == 2
        and len({r["rules"]["commitment"] for r in rounds}) == 2
        and len({r["rules"]["season"] for r in rounds}) == 2,
        "Missing rotation",
    )
    for r in rounds:
        rules = r["rules"]
        require(
            rules["worker"] == sha(WORKER)
            and rules["protocol"] == PROTOCOL
            and set(r["entries"]) == set(NAMES),
            "Bad receipt set",
        )
        eligible = []
        for k, item in r["entries"].items():
            v = item["result"]
            m = v["metrics"]
            require(
                v["policy"] == sha(examples / (k + ".wasm"))
                and v["worker"] == doc["worker"]
                and item["id"] == identity(v)
                and v["commitment"] == rules["commitment"]
                and v["protocol"] == PROTOCOL
                and v["season"] == rules["season"],
                "Receipt mismatch",
            )
            require(
                m["episodes"] == N * 2
                and 0 <= m["healthy_pct"] <= 100
                and m["eligible"] == (m["healthy_pct"] <= 10)
                and 0 <= m["accuracy"] <= 100
                and 0 < m["retained"] <= m["updates"] <= 5120
                and 0 <= m["queries"] <= 2
                and 0 <= m["interventions"] <= 2
                and 0 <= m["peak_fuel"] <= rules["fuel_per_episode"],
                "Bad metrics",
            )
            if m["eligible"]:
                eligible.append((-m["accuracy"], v["policy"], item["id"]))
        require(r["leaderboard"]["entries"][0]["receipt"] == min(eligible)[2], "Ranking mismatch")
    return True


def preview(public=DEV, examples=EXAMPLES):
    tasks = rows("dev", public)
    return {k: evaluate((examples / (k + ".wasm")).read_bytes(), tasks) for k in NAMES}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--rounds", nargs=2)
    p.add_argument("--write", action="store_true")
    p.add_argument("--public", type=Path, default=PUBLIC)
    p.add_argument("--dev", type=Path, default=DEV)
    p.add_argument("--examples", type=Path, default=EXAMPLES)
    a = p.parse_args()
    out = a.public / "trial.json"
    ref = a.public / "practice.json"
    if a.rounds:
        doc = run(a.root, a.rounds, a.examples)
        verify(doc, a.examples)
        if a.write:
            once(out, doc)
    else:
        verify(load(out), a.examples)
    table = preview(a.dev, a.examples)
    if a.write:
        once(ref, table)
    require(load(ref) == table, "Changed practice results")
    print("Verified public scores and two sealed rounds")
