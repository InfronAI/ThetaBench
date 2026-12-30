"""Concurrent authenticated HTTP + Docker season rehearsal across two 20-episode rounds."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any

from ..judge import once
from ..protocol import identity, load, require, sha
from . import ledger
from .client import request
from .examples import EXAMPLES, NAMES
from .image import image_id
from .runner import HERE, WORKER, evaluate
from .seasons import HOME, N, directory
from .service import server
from .spec import PROTOCOL, PUBLIC as DEV, STEPS
from .trees import rows
from .worker import FUEL

PUBLIC: Path = HERE / "data"
SCENARIOS: tuple[str, ...] = (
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
    "concurrent_parallel",
)


def run(root: Path, names: list[str], examples: Path = EXAMPLES) -> dict[str, Any]:
    image = image_id()
    rounds: list[dict[str, Any]] = []
    codes: dict[str, bool] = {}
    blobs = {k: (examples / f"{k}.wasm").read_bytes() for k in NAMES}
    with tempfile.TemporaryDirectory(prefix="theta-v11-trial-") as work:
        d = Path(work)
        for s_name in names:
            shutil.copytree(directory(root, s_name), directory(d, s_name))
        creds: dict[str, str] = {}
        for uid in ("alpha", "beta", "gamma"):
            f = d / f"{uid}.token"
            ledger.enroll(d, uid, f)
            creds[uid] = f.read_text().strip()
        with server(d, max_workers=2) as http:
            svc = threading.Thread(target=http.serve_forever, daemon=True)
            svc.start()

            def call(
                path: str,
                uid: str | None = None,
                body: bytes | None = None,
                season: str | None = None,
                expected: int = 200,
                protocol: str = PROTOCOL,
            ) -> dict[str, Any]:
                code, res = request(
                    http.server_port, path, creds.get(uid) if uid else None, body, season, protocol
                )
                require(code == expected, f"Expected HTTP {expected}, got {code}: {res}")
                return res

            try:
                for j, s_name in enumerate(names):
                    ledger.activate(d, s_name, image, quota=3)
                    rules = call("rules")
                    require(
                        rules["season"] == s_name
                        and rules["max_workers"] == 2
                        and not call("leaderboard")["entries"],
                        "Stale or misconfigured season",
                    )
                    call("submissions", None, blobs["keep"], s_name, 401)
                    call("submissions", "alpha", blobs["keep"], s_name, 409, "other")
                    require(call("me", "alpha")["remaining"] == 3, "Protocol check consumed quota")
                    if j > 0:
                        call("submissions", "alpha", blobs["keep"], names[j - 1], 409)

                    # True parallel submission across accounts alpha, beta, gamma!
                    parallel_plan = [
                        ("alpha", "active_forest"),
                        ("beta", "fixed_forest"),
                        ("gamma", "weight_undo"),
                    ]
                    with ThreadPoolExecutor(max_workers=3) as pool:
                        futs = {
                            k: pool.submit(call, "submissions", u, blobs[k], s_name)
                            for u, k in parallel_plan
                        }
                        # Verify non-blocking read while containers run
                        live_rules = call("rules")
                        require(live_rules["season"] == s_name, "Concurrent rules read failed")
                        submissions: dict[str, Any] = {k: fut.result() for k, fut in futs.items()}

                    # Sequential remaining submissions + quota/idempotency/rejection checks
                    for u, k in (
                        ("alpha", "free_probe"),
                        ("alpha", "keep"),
                        ("beta", "dqn"),
                    ):
                        entry = call("submissions", u, blobs[k], s_name)
                        require(
                            call("submissions", u, blobs[k], s_name) == entry,
                            "Idempotent re-submission returned different receipt",
                        )
                        submissions[k] = entry

                    # alpha has now used all 3 quota slots -> 4th distinct module returns 429
                    call("submissions", "alpha", blobs["stop"], s_name, 429)
                    # gamma submits invalid bytecode (consumes 1 slot -> 422), repeat returns 422
                    call("submissions", "gamma", b"corrupt", s_name, 422)
                    call("submissions", "gamma", b"corrupt", s_name, 422)
                    submissions["stop"] = call("submissions", "gamma", blobs["stop"], s_name)
                    require(
                        call("me", "alpha")["remaining"] == 0
                        and call("me", "beta")["remaining"] == 1
                        and call("me", "gamma")["remaining"] == 0,
                        "Per-account quota accounting mismatch",
                    )
                    board = call("leaderboard")
                    require(len(board["entries"]) >= 1, "No eligible entries on leaderboard")
                    rounds.append({"rules": rules, "entries": submissions, "leaderboard": board})
                    print(
                        "Concurrent HTTP+Docker audit",
                        s_name,
                        {
                            k: round(v["result"]["metrics"]["accuracy"], 3)
                            for k, v in submissions.items()
                        },
                        flush=True,
                    )

                if len(names) > 1:
                    ledger.revoke(d, "gamma")
                    call("me", "gamma", expected=401)
                    with ledger.transaction(d) as db:
                        db.execute("UPDATE seasons SET expires=0 WHERE active=1")
                    call("rules", expected=410)
                    codes = dict.fromkeys(SCENARIOS, True)
            finally:
                http.shutdown()
                svc.join()
    return {"image": image, "worker": sha(WORKER), "rounds": rounds, "checks": codes}


def verify(doc: dict[str, Any], examples: Path = EXAMPLES) -> bool:
    require(
        doc["worker"] == sha(WORKER) and doc["checks"] == dict.fromkeys(SCENARIOS, True),
        "Incomplete trial security verification",
    )
    rounds = doc["rounds"]
    require(
        len(rounds) == 2
        and len({r["rules"]["commitment"] for r in rounds}) == 2
        and len({r["rules"]["season"] for r in rounds}) == 2,
        "Season rotation commitment check failed",
    )
    for r in rounds:
        rules = r["rules"]
        require(
            rules["worker"] == sha(WORKER)
            and rules["protocol"] == PROTOCOL
            and set(r["entries"]) == set(NAMES),
            "Receipt set mismatch",
        )
        best_by_acct: dict[str, tuple[tuple[float, str], str]] = {}
        for k, item in r["entries"].items():
            v = item["result"]
            m = v["metrics"]
            require(
                v["policy"] == sha(examples / f"{k}.wasm")
                and v["worker"] == doc["worker"]
                and item["id"] == identity(v)
                and v["commitment"] == rules["commitment"]
                and v["protocol"] == PROTOCOL
                and v["season"] == rules["season"],
                f"Receipt signature mismatch for {k}",
            )
            require(
                m["episodes"] == N * 2
                and 0.0 <= m["healthy_pct"] <= 100.0
                and m["eligible"] == (m["healthy_pct"] <= 10.0)
                and 0.0 <= m["accuracy"] <= 100.0
                and 0.0 < m["retained"] <= m["updates"] <= float(STEPS)
                and 0.0 <= m["queries"] <= 2.0
                and 0.0 <= m["interventions"] <= 2.0
                and 0 <= m["peak_fuel"] <= rules["fuel_per_episode"],
                f"Metric bounds violated for {k}",
            )
            if m["eligible"]:
                acct = str(v["account"])
                sk = (-float(m["accuracy"]), str(v["policy"]))
                if acct not in best_by_acct or sk < best_by_acct[acct][0]:
                    best_by_acct[acct] = (sk, str(item["id"]))
        expected_receipts = [
            rec_id
            for _, (_, rec_id) in sorted(
                best_by_acct.items(), key=lambda kv: (kv[1][0], kv[0])
            )
        ]
        actual_receipts = [e["receipt"] for e in r["leaderboard"]["entries"]]
        require(actual_receipts == expected_receipts, "Leaderboard ranking order mismatch")
    return True


def preview(public: Path = DEV, examples: Path = EXAMPLES) -> dict[str, Any]:
    dev_rows = rows("dev", public)
    return {k: evaluate((examples / f"{k}.wasm").read_bytes(), dev_rows) for k in NAMES}


def verify_practice(recorded: dict[str, Any], actual: dict[str, Any]) -> None:
    """Scores must match exactly. Wasmtime accounts for initialization differently across hosts."""
    require(set(recorded) == set(actual) == set(NAMES), "Unexpected practice policies")
    for name in NAMES:
        old, new = dict(recorded[name]), dict(actual[name])
        for metrics in (old, new):
            fuel = metrics.pop("peak_fuel", None)
            require(type(fuel) is int and 0 < fuel <= FUEL, "Invalid fuel use")
        require(old == new, f"Practice scores drifted for {name}")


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
        doc = run(a.root, list(a.rounds), a.examples)
        verify(doc, a.examples)
        if a.write:
            once(out, doc)
    else:
        verify(load(out), a.examples)
    table = preview(a.dev, a.examples)
    if a.write and not ref.exists():
        once(ref, table)
    verify_practice(load(ref), table)
    print("Verified v1.1 practice scores and two concurrent sealed rounds")
