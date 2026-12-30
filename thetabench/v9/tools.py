"""Line-delimited JSON interface to a public task. No private task access."""

import argparse
import json
import sys

from ..longrun.spec import ACTS
from ..protocol import require
from ..v8.env import Control


def request(x):
    allowed = [k for i, k in enumerate(ACTS) if i != 2 or (x[2] and not x[4])]
    return {
        "stage": int(x[0]) + 1,
        "remaining_queries": int(x[2]),
        "remaining_changes": int(x[3]),
        "observation": x.tolist(),
        "tools": allowed,
    }


def interact(index, src, dst, live=False):
    if live:
        import torch

        torch.set_num_threads(1)
    env = Control(split="dev", backend="live" if live else "replay")
    try:
        x, _ = env.reset(options={"index": index})
        while True:
            print(json.dumps(request(x), allow_nan=False), file=dst, flush=True)
            s = src.readline(2049)
            require(0 < len(s) <= 2048, "Expected one tool choice")
            v = json.loads(s)
            require(type(v) is dict and list(v) == ["tool"] and v["tool"] in ACTS, "Unknown tool")
            x, r, d, _, meta = env.step(ACTS.index(v["tool"]))
            if d:
                print(json.dumps({"reward": r, **meta}, allow_nan=False), file=dst, flush=True)
                return meta
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, choices=range(12), default=0)
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    interact(a.index, sys.stdin, sys.stdout, a.live)
