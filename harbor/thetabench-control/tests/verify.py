"""Validate a small JSON artifact. Never execute submitted code."""
from pathlib import Path
import json
import math


def check(condition):
    if not condition:
        raise ValueError("Submission did not pass")


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj))
    return obj


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


path = Path("/app/answer.json")
check(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16384)
answer = json.loads(path.read_bytes(), object_pairs_hook=unique)
check(type(answer) is dict)

check(set(answer) == {"inspect", "loss", "body", "head", "pressure"})
stages = answer["inspect"]
check(type(stages) is list and len(stages) == 2 and all(type(x) is int for x in stages))
check(1 <= stages[0] < stages[1] <= 6)
limits = [answer[name] for name in ("loss", "body", "head", "pressure")]
check(all(number(t) and t >= 0 for t in limits))
total = 0
for pair in json.loads(Path("/tests/dev.json").read_bytes()):
    for disturbed, tree in enumerate(pair):
        k = "s"
        while isinstance(tree[k], list):
            loss, body, head, pressure = tree[k]
            undo = loss > limits[0] or (len(k) in stages and (body > limits[1] or head > limits[2] or pressure > limits[3]))
            check(disturbed or not undo)
            k += str(int(undo))
        total += tree[k]
print("Validation accuracy", total / (12 * 4167))
check(total * 1000 >= 365 * 12 * 4167)
