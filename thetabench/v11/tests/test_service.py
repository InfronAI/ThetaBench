"""Unit tests for Wasm multi-forest compiler, Docker flags, WAL ledger, and concurrent HTTP service."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch

import wasmtime

from thetabench.protocol import load, sha
from thetabench.v11 import ledger, service, trial
from thetabench.v11.client import request
from thetabench.v11.examples import verify as verify_wasm_exports
from thetabench.v11.runner import Rejected, evaluate, runner_command
from thetabench.v11.seasons import directory
from thetabench.v11.spec import PROTOCOL, STEPS
from thetabench.v11.trees import rows


class WorkerAndWasmTests(unittest.TestCase):
    def test_wasm_multi_forest_and_dqn_equivalence(self) -> None:
        self.assertGreater(verify_wasm_exports(), 1000)

    def test_docker_isolation_flags(self) -> None:
        cmd = runner_command("sha256:" + "0" * 64, "unit-test")
        for flag in (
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
            self.assertIn(flag, cmd)
        self.assertFalse(set(cmd) & {"-v", "--mount", "-e", "--env-file", "--privileged"})

    def test_malicious_and_invalid_wasm_rejected(self) -> None:
        ep = rows("dev")[:2]
        bad_wats = [
            '(module (import "host" "call" (func)))',
            '(module (memory (export "memory") 1) (func (export "choose") (result i32) i32.const 0))',
            '(module (memory (export "memory") 4) (func (export "choose") (param i32 i32) (result i32) i32.const 0))',
            '(module (memory (export "memory") 1) (func (export "choose") (param i32 i32) (result i32) i32.const 9))',
            '(module (memory (export "memory") 1) (func (export "choose") (param i32 i32) (result i32) (loop (br 0)) unreachable))',
        ]
        for raw in [b"bad", b"_" * 196609, *(bytes(wasmtime.wat2wasm(src)) for src in bad_wats)]:
            with self.subTest(raw=raw[:12]), self.assertRaises(Rejected):
                evaluate(raw, ep)

    def test_per_episode_store_reset(self) -> None:
        blob = bytes(
            wasmtime.wat2wasm(
                """(module (memory (export "memory") 1)
                  (global $seen (mut i32) (i32.const 0))
                  (func (export "choose") (param i32 i32) (result i32)
                    global.get $seen if (result i32) i32.const 0 else i32.const 1 end
                    i32.const 1 global.set $seen))"""
            )
        )
        score = evaluate(blob, rows("dev")[:4])
        self.assertEqual(score["interventions"], 1.0)
        self.assertEqual(score["retained"], float(STEPS - 16))
        self.assertFalse(score["eligible"])


class ConcurrentServiceAndLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        ledger.enroll(self.root, "agent1", self.root / "t1")
        ledger.enroll(self.root, "agent2", self.root / "t2")
        self.t1 = (self.root / "t1").read_text().strip()
        self.t2 = (self.root / "t2").read_text().strip()
        self.assertEqual((self.root / "t1").stat().st_mode & 0o777, 0o600)
        self.image = "sha256:" + "b" * 64
        with ledger.transaction(self.root) as db:
            db.execute(
                "INSERT INTO seasons VALUES(?, ?, ?, ?, ?, ?, 1)",
                ("autumn", "commit11", int(time.time()) + 600, 2, sha(service.WORKER), self.image),
            )

    def test_parallel_reservations_and_smuggling_guard(self) -> None:
        def attempt(idx: int) -> int:
            try:
                ledger.reserve(self.root, self.t1, "autumn", f"hash-{idx}")
                return 200
            except ledger.ClientError as exc:
                return exc.status

        with ThreadPoolExecutor(max_workers=6) as pool:
            codes = list(pool.map(attempt, range(8)))
        self.assertEqual(sorted(codes), [200] * 2 + [429] * 6)
        self.assertEqual(ledger.info(self.root, self.t1)["remaining"], 0)

        with service.server(self.root, max_workers=2) as srv:
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                conn.request(
                    "POST",
                    "/v1/submissions",
                    b"0\r\n\r\n",
                    {
                        "Authorization": "Bearer " + self.t2,
                        "Content-Type": "application/wasm",
                        "Theta-Protocol": PROTOCOL,
                        "Theta-Season": "autumn",
                        "Transfer-Encoding": "chunked",
                        "Content-Length": "5",
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 413)
                conn.close()
            finally:
                srv.shutdown()
                th.join()

    def test_concurrent_http_evaluations_do_not_block_reads(self) -> None:
        barrier = threading.Barrier(2)

        def fake_eval(blob: bytes, _cohort: Any, _img: str) -> dict[str, Any]:
            barrier.wait(timeout=5)
            time.sleep(0.08)
            return {
                "eligible": True,
                "accuracy": 55.0 + float(blob[0] % 5),
                "healthy_pct": 0.0,
            }

        with (
            patch.object(service, "image_id", return_value=self.image),
            patch.object(service, "load_season", return_value=[]),
            patch.object(service, "seal", return_value="commit11"),
            patch.object(service, "evaluate", side_effect=fake_eval),
            service.server(self.root, max_workers=2) as http,
        ):
            th = threading.Thread(target=http.serve_forever, daemon=True)
            th.start()
            try:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    f1 = pool.submit(
                        request, http.server_port, "submissions", self.t1, b"\x01wasm", "autumn"
                    )
                    f2 = pool.submit(
                        request, http.server_port, "submissions", self.t2, b"\x02wasm", "autumn"
                    )
                    code_r, rules = request(http.server_port, "rules")
                    self.assertEqual(code_r, 200)
                    self.assertEqual(rules["max_workers"], 2)
                    s1, _ = f1.result()
                    s2, _ = f2.result()
                    self.assertEqual((s1, s2), (200, 200))
                board = ledger.leaderboard(self.root)
                self.assertEqual(len(board["entries"]), 2)
            finally:
                http.shutdown()
                th.join()

    def test_refund_on_infra_error_vs_rejection(self) -> None:
        with (
            patch.object(service, "image_id", return_value=self.image),
            patch.object(service, "load_season", return_value=[]),
            patch.object(service, "seal", return_value="commit11"),
        ):
            with (
                patch.object(service, "evaluate", side_effect=TimeoutError),
                self.assertRaises(TimeoutError),
            ):
                service.submit(self.root, self.t1, "autumn", b"m1")
            self.assertEqual(ledger.info(self.root, self.t1)["remaining"], 2)
            with patch.object(service, "evaluate", side_effect=Rejected):
                with self.assertRaises(ledger.ClientError) as err:
                    service.submit(self.root, self.t1, "autumn", b"m1")
                self.assertEqual(err.exception.status, 422)
            self.assertEqual(ledger.info(self.root, self.t1)["remaining"], 1)
            with self.assertRaises(ValueError):
                directory(self.root, "../escape")


class SealedReleaseTests(unittest.TestCase):
    def test_receipts_and_practice(self) -> None:
        doc = load(trial.PUBLIC / "trial.json")
        trial.verify(doc)
        doc["rounds"][0]["entries"]["keep"]["result"]["metrics"]["accuracy"] += 1.0
        with self.assertRaises(ValueError):
            trial.verify(doc)
        recorded = load(trial.PUBLIC / "practice.json")
        observed = trial.preview()
        trial.verify_practice(recorded, observed)
        observed["keep"]["peak_fuel"] = trial.FUEL + 1
        with self.assertRaises(ValueError):
            trial.verify_practice(recorded, observed)
        observed["keep"]["peak_fuel"] = 36
        observed["keep"]["accuracy"] += 0.001
        with self.assertRaises(ValueError):
            trial.verify_practice(recorded, observed)
