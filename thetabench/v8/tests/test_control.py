import unittest
from copy import deepcopy

import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from thetabench.longrun.spec import done, histories, key
from thetabench.v8.env import Control
from thetabench.v8.learn import Constrained, load_agents, project
from thetabench.v8.protocol import grid, schedules
from thetabench.v8.stats import report
from thetabench.v8.timing import run
from thetabench.v8.trees import rows, tasks
from thetabench.v8.verify import check, verify


class ControlTests(unittest.TestCase):
    def test_gym(self):
        e = gym.make("ThetaBench/Control-v0", split="dev")
        check_env(e.unwrapped, skip_render_check=True)
        with self.assertRaises(ValueError):
            Control(split="test")
        with self.assertRaises(ValueError):
            e.reset(options={"index": 12})
        e.close()

    def test_budgets(self):
        e = Control()
        x, _ = e.reset(seed=42)
        self.assertFalse(x[19:23].any())
        paid = e.step(2)[0]
        self.assertTrue(paid[19:23].any())
        x, _, _, _, m = e.step(2)
        self.assertTrue(m["denied"])
        self.assertFalse(x[19:23].any())
        e.step(2)
        e.step(6)
        e.step(2)
        _, _, d, _, meta = e.step(1)
        self.assertTrue(d)
        self.assertEqual((meta["refused"], meta["retained"], meta["updates"]), (2, 5040, 5120))
        with self.assertRaises(gym.error.ResetNeeded):
            e.step(0)

    def test_tree_exhaustion(self):
        paths = [p for p in histories() if done(p)]
        n = 0
        for split in ("train", "dev"):
            env = Control(split=split)
            for i, row in enumerate(env.replay):
                for p in paths:
                    x, _ = env.reset(options={"index": i})
                    for j, a in enumerate(p):
                        if j < 2:
                            x = env.step(2)[0]
                        x, r, d, tr, info = env.step(a)
                        self.assertFalse(tr)
                        self.assertEqual(d, j == len(p) - 1)
                        self.assertEqual(r, row["ends"][key(p)]["correct"] / 4167 if d else 0)
                    self.assertEqual(info["path"], list(p))
                    self.assertEqual(info["saved"], 5120 - info["updates"])
                    self.assertEqual(info["intervened"], any(p))
                    n += 1
        self.assertEqual(n, 13636)

    def test_registration_and_pairing(self):
        groups = [{c["seed"] for c in group} for group in [tasks("train"), tasks("dev"), grid()]]
        self.assertEqual(len(set.union(*groups)), 38)
        for c in grid():
            t, events = schedules(c, "dry")
            self.assertEqual(events["silent"][t], "silent")
            self.assertEqual(events["moment"][t], "moment")
            self.assertEqual(events["compound"].count("ok"), 3)
        for split in ("train", "dev"):
            batch = rows(split)
            for a, b in zip(batch[::2], batch[1::2], strict=True):
                self.assertEqual(a["case"]["seed"], b["case"]["seed"])
                for i, event in enumerate(b["case"]["events"]):
                    k = "s" + "0" * i
                    if event in ("silent", "moment"):
                        self.assertEqual(a["nodes"][k][:14], b["nodes"][k][:14])
                    if event != "ok":
                        break
                    self.assertEqual(a["nodes"][k], b["nodes"][k])

    def test_gate_and_dual(self):
        g = load_agents()["gates"]
        e = Control()
        x, _ = e.reset(options={"index": 0})
        x[11] = 0
        self.assertEqual(project(x, g, 7), 0)
        x[11] = 1
        self.assertEqual(project(x, g, 1), 1)
        x[0] = 1
        self.assertEqual(project(x, g, 0), 2)
        c = Constrained(e, "dual", g)
        for _ in range(32):
            c.reset(options={"index": 0})
            c.step(7)
        self.assertGreater(c.price, 0)
        c.reset(options={"index": 0})
        self.assertAlmostEqual(c.step(7)[1] + c.price, e.record["ends"]["s7"]["correct"] / 4167)
        c.reset(options={"index": 1})
        self.assertAlmostEqual(c.step(7)[1], e.record["ends"]["s7"]["correct"] / 4167)

    def test_live_cache(self):
        self.assertEqual(len(run()), 7)

    def test_board(self):
        b = verify()
        for name in ("queries", "updates", "accuracy", "retained", "healthy_delta"):
            changed = deepcopy(b)
            changed["policies"]["keep"][name] += 1
            with self.assertRaises(ValueError):
                check(changed)
        altered = deepcopy(b["policies"])
        altered["gated801"]["health"] = [1, 1, 1] + [0] * 21
        altered["gated802"]["health"] = [0] * 24
        s = report(altered)
        self.assertLess(s["groups"]["gated"]["rate"], 10)
        self.assertFalse(s["success"])
