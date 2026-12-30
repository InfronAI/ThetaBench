"""Unit and invariant tests for ThetaBench 1.1 Diagnose-v0 environment, telemetry, and study."""

from __future__ import annotations

import ast
from copy import deepcopy
import unittest
import warnings

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import thetabench.v11  # noqa: F401
from thetabench.protocol import ROOT
from thetabench.v11 import calibrate
from thetabench.v11.env import DiagnoseEnv
from thetabench.v11.learn import ConstrainedWrapper, load_agents, project_gated_rl
from thetabench.v11.protocol import grid, schedules
from thetabench.v11.spec import HERE, STEPS, done, histories, key
from thetabench.v11.stats import report
from thetabench.v11.timing import run as run_timings
from thetabench.v11.trees import rows, tasks
from thetabench.v11.verify import check, verify


class DiagnoseTests(unittest.TestCase):
    def test_gym_finite_bounds_zero_warnings(self) -> None:
        env = gym.make("ThetaBench/Diagnose-v0", split="dev")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env.unwrapped, skip_render_check=True)
        box_warnings = [w for w in caught if "Box observation space" in str(w.message)]
        self.assertEqual(box_warnings, [])
        with self.assertRaises(ValueError):
            DiagnoseEnv(split="test")
        with self.assertRaises(ValueError):
            env.reset(options={"index": 99})
        env.close()

    def test_paid_telemetry_masking_and_budgets(self) -> None:
        env = DiagnoseEnv(split="train")
        x, _ = env.reset(seed=42)
        self.assertFalse(bool(x[21:29].any()))
        paid_x = env.step(2)[0]
        self.assertTrue(bool(paid_x[21:29].any()))
        # Duplicate query in same stage is denied and advances as keep, hiding paid slice for next stage
        next_x, _, _, _, meta = env.step(2)
        self.assertTrue(meta["denied"])
        self.assertFalse(bool(next_x[21:29].any()))
        env.step(2)
        env.step(6)
        env.step(2)
        _, _, d, _, final_meta = env.step(1)
        self.assertTrue(d)
        self.assertEqual(
            (final_meta["refused"], final_meta["retained"], final_meta["updates"]),
            (2, STEPS - 80, STEPS),
        )
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(0)
        env.close()

    def test_tree_exhaustion_and_twin_zero_leakage(self) -> None:
        terminal_paths = [p for p in histories() if done(p)]
        total = 0
        for split in ("train", "dev"):
            env = DiagnoseEnv(split=split)
            batch = env.replay
            for a, b in zip(batch[::2], batch[1::2], strict=True):
                self.assertEqual(a["case"]["seed"], b["case"]["seed"])
                for st, ev in enumerate(b["case"]["events"]):
                    k = "s" + "0" * st
                    if ev == "silent":
                        self.assertEqual(a["nodes"][k][:16], b["nodes"][k][:16])
                        self.assertNotEqual(a["nodes"][k][16:20], b["nodes"][k][16:20])
                    elif ev == "moment":
                        self.assertEqual(a["nodes"][k][:20], b["nodes"][k][:20])
                        self.assertNotEqual(a["nodes"][k][20:24], b["nodes"][k][20:24])
                    if ev != "ok":
                        break
                    self.assertEqual(a["nodes"][k], b["nodes"][k])
            for idx, row in enumerate(batch):
                for p in terminal_paths:
                    env.reset(options={"index": idx})
                    for j, act in enumerate(p):
                        if j < 2:
                            env.step(2)
                        _, rew, d, tr, info = env.step(act)
                        self.assertFalse(tr)
                        self.assertEqual(d, j == len(p) - 1)
                        self.assertAlmostEqual(
                            rew, row["ends"][key(p)]["correct"] / 4167.0 if d else 0.0
                        )
                    self.assertEqual(info["path"], list(p))
                    self.assertEqual(info["saved"], STEPS - info["updates"])
                    self.assertEqual(info["intervened"], any(p))
                    total += 1
            env.close()
        self.assertEqual(total, 32 * 487)

    def test_disjoint_registered_cohorts(self) -> None:
        cohorts = [
            {c["seed"] for c in grp}
            for grp in (tasks("train"), tasks("dev"), calibrate.grid(), grid())
        ]
        self.assertEqual(sum(len(s) for s in cohorts), len(set.union(*cohorts)))
        for c in grid():
            t, ev_map = schedules(c, "dry-run-key")
            self.assertLess(t, 5)
            self.assertEqual(ev_map["surge_lr"][t], "surge_lr")
            self.assertEqual(ev_map["moment"][t], "moment")
            self.assertEqual(ev_map["compound"].count("ok"), 3)

    def test_gate_and_dual_wrapper(self) -> None:
        gates = load_agents()["gates"]
        env = DiagnoseEnv(split="train")
        x, _ = env.reset(options={"index": 0})
        x[11] = 0.0
        x[20] = 0.0
        self.assertEqual(project_gated_rl(x, gates, 7), 0)
        x[11] = 1.5
        self.assertEqual(project_gated_rl(x, gates, 3), 3)
        x[0] = 1.0
        self.assertEqual(project_gated_rl(x, gates, 0), 2)
        wrapped = ConstrainedWrapper(env, "dual", gates)
        for _ in range(32):
            wrapped.reset(options={"index": 0})
            wrapped.step(7)
        self.assertGreater(wrapped.price, 0.0)
        env.close()

    def test_timings_and_tamper_detection(self) -> None:
        self.assertEqual(len(run_timings()), 7)
        b = verify()
        for field in ("queries", "updates", "accuracy", "retained", "healthy_delta"):
            mutated = deepcopy(b)
            mutated["policies"]["keep"][field] += 1
            with self.assertRaises(ValueError):
                check(mutated)
        altered = deepcopy(b["policies"])
        altered["active_forest"]["health"] = [1, 1, 1] + [0] * 21
        res = report(altered)
        self.assertFalse(res["success"])

    def test_100_percent_type_annotations_in_v11(self) -> None:
        targets = [*sorted(HERE.rglob("*.py")), ROOT / "review_theta_v11.py"]
        for path in targets:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    has_ret = node.returns is not None
                    args = [a for a in node.args.args if a.arg not in ("self", "cls")]
                    all_args = all(a.annotation is not None for a in args)
                    self.assertTrue(
                        has_ret and all_args,
                        f"Missing type annotation on {path.name}:{node.name}",
                    )
