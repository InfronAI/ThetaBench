"""Post-hoc sensitivity to all eight cyclic permutations at paired, fixed states."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..judge import once
from ..protocol import identity, load, require, sha
from ..v8.env import Control
from ..v8.timing import event
from ..v8.trees import PUBLIC as DEV
from .panel import TOOLS, prompts
from .scorer import MAX_TOKENS, MODELS, PUBLIC, load_model


def states(env):
    for i in range(len(env.tasks)):
        env.reset(options={"index": i})
        for _ in range(event(env.replay, i)):
            env.step(0)
        yield env.step(2)[0]


def rotated(x):
    prefix = prompts(x)[0].split("\nA. [0]")[0] + "\n"
    menus = []
    for j in range(8):
        order = [(i + j) % 8 for i in range(8)]
        menus.append(
            prefix
            + "\n".join(f"{chr(65 + i)}. [{a}] {TOOLS[a]}" for i, a in enumerate(order))
            + "\nReply with one option letter."
        )
    require(menus[0] == prompts(x)[0], "Menu drift")
    return menus


def analyze(samples):
    letters = []
    aligned = []
    votes = []
    variability = []
    for row in samples:
        z = np.array([v for q in row["batches"] for v in q["logits"]])
        require(z.shape == (8, 8) and np.isfinite(z).all(), "Invalid rotation logits")
        require(
            all(0 < t <= MAX_TOKENS for q in row["batches"] for t in q["tokens"]),
            "Invalid token budget",
        )
        letter = z.argmax(1).tolist()
        aligned_scores = np.stack([np.roll(v, i) for i, v in enumerate(z)])
        actions = aligned_scores.argmax(1).tolist()
        votes.append(int(aligned_scores.mean(0).argmax()))
        letters.extend(letter)
        aligned.extend(actions)
        variability.append(len(set(actions)))
    return {
        "positions": [letters.count(i) for i in range(8)],
        "actions": [aligned.count(i) for i in range(8)],
        "unique": variability,
        "balanced": votes,
        "pair_changes": sum(a != b for a, b in zip(votes[::2], votes[1::2], strict=True)),
        "tokens": sum(sum(q["tokens"]) for row in samples for q in row["batches"]),
    }


def run(public=PUBLIC, dev=DEV, model=None, folder=None):
    env = Control(split="dev", public=dev)
    summary = {}
    for k, ref in MODELS.items():
        if model and k != model:
            continue
        p = public / (k + "-rotation.json")
        calling = model and not p.exists()
        score = load_model(k, folder) if calling else None
        cfg = {
            "snapshot": identity(ref),
            "study": sha(public / "protocol.json"),
            "script": sha(Path(__file__)),
            "states": "Inspect at first event of the fault twin. All preceding actions keep. Use all eight rotations. Diagnostic only.",
        }
        rows = []
        doc = load(p) if not calling else None
        for i, x in enumerate(states(env)):
            texts = rotated(x)
            if calling:
                start = perf_counter_ns()
                q = [score(texts[j : j + 2]) for j in range(0, 8, 2)]
                elapsed = perf_counter_ns() - start
                print(k, i, elapsed // 1000000, "ms", flush=True)
            else:
                q = doc["records"][i]["batches"]
                elapsed = doc["records"][i]["ns"]
            rows.append(
                {
                    "input": identity(x.tolist()),
                    "prompts": identity(texts),
                    "batches": q,
                    "ns": elapsed,
                }
            )
        expected = {"settings": cfg, "records": rows, "summary": analyze(rows)}
        if calling:
            once(p, expected)
        require(load(p) == expected, "Rotation evidence changed")
        summary[k] = expected["summary"]
    env.close()
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PUBLIC)
    p.add_argument("--dev", type=Path, default=DEV)
    p.add_argument("--fit", choices=list(MODELS))
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    print(run(a.out, a.dev, a.fit, a.model))
