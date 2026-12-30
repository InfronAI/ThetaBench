import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import wasmtime

from thetabench.protocol import load, sha
from thetabench.v8.trees import rows
from thetabench.v10 import ledger, service, trial
from thetabench.v10.examples import verify
from thetabench.v10.runner import Rejected, evaluate, runner_command
from thetabench.v10.seasons import directory


class WorkerTests(unittest.TestCase):
    def test_wasm_equivalence(self):
        self.assertGreater(verify(), 500)

    def test_isolation(self):
        cmd = runner_command("sha256:" + "0" * 64, "only-test")
        for item in (
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            "--pids-limit=32",
            "--memory=256m",
            "--cpus=1",
            "--pull=never",
        ):
            self.assertIn(item, cmd)
        self.assertFalse(set(cmd) & {"-v", "--mount", "-e", "--env-file", "--privileged"})

    def test_invalid_modules(self):
        ep = rows("dev")[:2]
        bad = [
            '(module (import "host" "call" (func)))',
            '(module (memory (export "memory") 1) (func (export "choose") (result i32) i32.const 0))',
        ]
        for pages, body in (
            (4, "i32.const 1"),
            (1, "i32.const 9"),
            (1, "(loop (br 0)) unreachable"),
        ):
            bad.append(
                f'(module (memory (export "memory") {pages}) (func (export "choose") (param i32 i32) (result i32) {body}))'
            )
        for raw in [b"bad", b"_" * 196609, *(bytes(wasmtime.wat2wasm(k)) for k in bad)]:
            with self.subTest(raw=raw[:12]), self.assertRaises(Rejected):
                evaluate(raw, ep)

    def test_episode_reset(self):
        b = wasmtime.wat2wasm("""(module (memory (export "memory") 1)
          (global $seen (mut i32) (i32.const 0))
          (func (export "choose") (param i32 i32) (result i32)
              global.get $seen if (result i32) i32.const 0 else i32.const 1 end
              i32.const 1 global.set $seen))""")
        score = evaluate(bytes(b), rows("dev")[:4])
        self.assertEqual(score["interventions"], 1)
        self.assertEqual(score["retained"], 5104)
        self.assertFalse(score["eligible"])


class LedgerTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        ledger.enroll(self.root, "agent1", self.root / "token")
        self.token = (self.root / "token").read_text().strip()
        self.assertEqual((self.root / "token").stat().st_mode & 0o777, 0o600)
        self.image = "sha256:" + "a" * 64
        with ledger.transaction(self.root) as db:
            db.execute(
                "INSERT INTO seasons VALUES(?,?,?,?,?,?,1)",
                ("spring", "commit", int(time.time()) + 600, 2, sha(service.WORKER), self.image),
            )

    def test_auth_expiry(self):
        self.assertEqual(ledger.info(self.root, self.token)["remaining"], 2)
        with self.assertRaises(ledger.ClientError):
            ledger.info(self.root, "bad")
        with ledger.transaction(self.root) as db:
            db.execute("UPDATE accounts SET expires=0")
        with self.assertRaises(ledger.ClientError):
            ledger.info(self.root, self.token)
        self.assertNotIn(self.token.encode(), (self.root / "organizer.sqlite3").read_bytes())
        ledger.revoke(self.root, "agent1")
        with ledger.transaction(self.root) as db:
            db.execute("UPDATE seasons SET expires=0")
        with self.assertRaises(ledger.ClientError):
            ledger.info(self.root)

    def test_parallel_reservations(self):
        def attempt(k):
            try:
                ledger.reserve(self.root, self.token, "spring", str(k))
                return 200
            except ledger.ClientError as e:
                return e.status

        with ThreadPoolExecutor(max_workers=6) as pool:
            codes = list(pool.map(attempt, range(8)))
        self.assertEqual(sorted(codes), [200] * 2 + [429] * 6)
        self.assertEqual(ledger.info(self.root, self.token)["remaining"], 0)

    def test_refund_vs_rejection(self):
        with (
            patch.object(service, "image_id", return_value=self.image),
            patch.object(service, "load_season", return_value=[]),
            patch.object(service, "seal", return_value="commit"),
        ):
            with (
                patch.object(service, "evaluate", side_effect=TimeoutError),
                self.assertRaises(TimeoutError),
            ):
                service.submit(self.root, self.token, "spring", b"model")
            self.assertEqual(ledger.info(self.root, self.token)["remaining"], 2)
            with patch.object(service, "evaluate", side_effect=Rejected):
                for _ in range(2):
                    with self.assertRaises(ledger.ClientError) as error:
                        service.submit(self.root, self.token, "spring", b"model")
                    self.assertEqual(error.exception.status, 422)
            self.assertEqual(ledger.info(self.root, self.token)["remaining"], 1)
            with patch.object(
                service,
                "evaluate",
                return_value={"eligible": True, "accuracy": 42, "healthy_pct": 0},
            ) as compute:
                r = service.submit(self.root, self.token, "spring", b"next")
                self.assertEqual(service.submit(self.root, self.token, "spring", b"next"), r)
                self.assertEqual(compute.call_count, 1)
            self.assertEqual(ledger.leaderboard(self.root)["entries"][0]["accuracy"], 42)
            with self.assertRaises(ledger.ClientError) as error:
                service.submit(self.root, self.token, "spring", b"third")
            self.assertEqual(error.exception.status, 429)

    def test_stale_and_season(self):
        with self.assertRaises(ledger.ClientError):
            ledger.reserve(self.root, self.token, "fall", "x")
        ledger.reserve(self.root, self.token, "spring", "same")
        with self.assertRaises(ledger.ClientError):
            ledger.reserve(self.root, self.token, "spring", "same")
        with ledger.transaction(self.root) as db:
            db.execute("UPDATE entries SET started=0")
        self.assertEqual(ledger.info(self.root, self.token)["remaining"], 2)
        with self.assertRaises(ValueError):
            directory(self.root, "../season")


class Release(unittest.TestCase):
    def test_receipts(self):
        doc = load(trial.PUBLIC / "trial.json")
        trial.verify(doc)
        doc["rounds"][0]["entries"]["keep"]["result"]["metrics"]["accuracy"] += 1
        with self.assertRaises(ValueError):
            trial.verify(doc)

    def test_practice(self):
        self.assertEqual(trial.preview(), load(trial.PUBLIC / "practice.json"))
