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

reference = json.loads(Path("/tests/expected.json").read_bytes())
check(answer == reference)
check(all(type(v) is list and all(type(i) is int for i in v) for v in answer.values()))
