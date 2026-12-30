import io
import json
import unittest
from copy import deepcopy

from thetabench.protocol import load
from thetabench.v8.env import Control
from thetabench.v8.learn import load_agents
from thetabench.v9.panel import PUBLIC, choose, episode, run
from thetabench.v9.rotation import run as rotation
from thetabench.v9.tools import interact


class Panel(unittest.TestCase):
    def test_tool(self):
        out = io.StringIO()
        actions = "".join(json.dumps({"tool": k}) + "\n" for k in ("inspect", "inspect", "stop"))
        result = interact(3, io.StringIO(actions), out)
        self.assertEqual(result["refused"], 1)
        states = [json.loads(s) for s in out.getvalue().splitlines()]
        self.assertFalse(any(states[0]["observation"][19:23]))
        self.assertNotIn("inspect", states[1]["tools"])
        self.assertTrue(any(states[1]["observation"][19:23]))
        self.assertTrue(result["early_stop"] and result["intervened"])
        with self.assertRaises(ValueError):
            interact(0, io.StringIO('{"tool":"bad"}\n'), out)

    def test_orders(self):
        v = {"tokens": [510, 510], "logits": [[0, 5, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 4, 0]]}
        self.assertEqual(choose(None, v, False, None)[:2], (1, [1, 1]))
        v["tokens"][0] = 641
        with self.assertRaises(ValueError):
            choose(None, v, False, None)
        v["tokens"][0] = 1
        v["logits"][1][0] = float("nan")
        with self.assertRaises(ValueError):
            choose(None, v, False, None)

    def test_replay(self):
        self.assertEqual(run(), load(PUBLIC / "comparison.json"))
        env = Control(split="dev")
        name = "smol-direct"
        trace = load(PUBLIC / "smol.json")["data"][name][0]
        for key in ("input", "action", "prompt"):
            altered = deepcopy(trace)
            altered["steps"][0][key] = None
            with self.assertRaises(ValueError):
                episode(name, env, 0, load_agents(), record=altered)

    def test_rotation(self):
        for stats in rotation().values():
            self.assertEqual(sum(stats["positions"]), 96)
            self.assertEqual(len(stats["balanced"]), 12)
