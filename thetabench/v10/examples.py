"""Reference policies including an executable, numerically checked DQN export."""

import argparse
from pathlib import Path

import wasmtime as w

from ..protocol import require
from ..v8.env import Control
from ..v8.learn import decide, load_agents
from ..v8.trees import PUBLIC
from .runner import HERE
from .worker import compile_agent, instance

EXAMPLES = HERE / "examples"
NAMES = ("keep", "fixed", "stop", "dqn")


def dqn(actor):
    require(actor["method"] == "dqn", "Expected DQN")
    body = [
        '(module (memory (export "memory") 1) (func (export "choose") (param i32 i32) (result i32) (local $v f32) (local $best i32)'
    ]
    start = 512
    for i, (m, s) in enumerate(zip(actor["std"]["mean"], actor["std"]["scale"], strict=True)):
        body.append(f"""i32.const {start + 4 * i} i32.const {4 * i} f32.load f64.promote_f32
          f64.const {m} f64.sub f64.const {s} f64.div f64.const -6 f64.max f64.const 6 f64.min f32.demote_f64 f32.store""")
    for j, (W, b) in enumerate(actor["layers"]):
        for k, (row, bias) in enumerate(zip(W, b, strict=True)):
            body.append(f"i32.const {start + 512 + 4 * k} f32.const 0")
            for i, v in enumerate(row):
                body.append(f"i32.const {start + 4 * i} f32.load f32.const {v} f32.mul f32.add")
            body.append(f"f32.const {bias} f32.add")
            if j + 1 < len(actor["layers"]):
                body.append("f32.const 0 f32.max")
            body.append("f32.store")
        start += 512
    body.append(f"i32.const {start} f32.load local.set $v")
    for i in range(1, 8):
        body.append(f"""i32.const {start + i * 4} f32.load local.get $v f32.gt if
        i32.const {i} local.set $best i32.const {start + i * 4} f32.load local.set $v end""")
    body.append("local.get $best))")
    return bytes(w.wat2wasm("\n".join(body)))


def exports(agents):
    return {
        k: dqn(agents["actors"]["dqn801"])
        if k == "dqn"
        else bytes(w.wat2wasm((EXAMPLES / f"{k}.wat").read_text()))
        for k in NAMES
    }


def verify(public=PUBLIC, examples=EXAMPLES, write=False):
    agents = load_agents(public)
    blobs = exports(agents)
    for name, blob in blobs.items():
        f = examples / (name + ".wasm")
        if write and not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(blob)
        require(f.read_bytes() == blob, "Rebuild from the bound policy")
    programs = {k: compile_agent(v) for k, v in blobs.items()}
    n = 0
    for split in ("train", "dev"):
        env = Control(split=split, public=public)
        for i in range(len(env.tasks)):
            for k in NAMES:
                run = instance(*programs[k])
                x, _ = env.reset(options={"index": i})
                while True:
                    a, _ = run(x)
                    name = {"fixed": "undo", "dqn": "dqn801"}.get(k, k)
                    expected = 7 if k == "stop" else decide(name, x, agents)
                    require(a == expected, "Different portable action")
                    n += 1
                    x, _, done, _, _ = env.step(a)
                    if done:
                        break
        env.close()
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--examples", type=Path, default=EXAMPLES)
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    print("Verified portable policy decisions", verify(a.public, a.examples, a.write))
