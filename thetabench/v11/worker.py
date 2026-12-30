"""Standalone Wasm host for ThetaBench/Diagnose-1.1 (40-float ABI, no WASI, no imports)."""

from __future__ import annotations

import base64
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import struct
import sys
from typing import Callable

import wasmtime as w

LIMIT: int = 196608
FUEL: int = 500000
WIDTH: int = 40
RUNTIME: str = "51.0.0"


def compile_agent(blob: bytes) -> tuple[w.Engine, w.Module]:
    if not (0 < len(blob) <= LIMIT and blob[:8] == b"\0asm\1\0\0\0"):
        raise ValueError("Valid binary Wasm module (<= 192 KiB) required")
    cfg = w.Config()
    cfg.consume_fuel = True
    cfg.parallel_compilation = False
    engine = w.Engine(cfg)
    module = w.Module(engine, blob)
    if module.imports:
        raise ValueError("Host imports are prohibited")
    return engine, module


def instance(engine: w.Engine, module: w.Module) -> Callable[[list[float] | object], list[int]]:
    store = w.Store(engine)
    store.set_limits(memory_size=LIMIT, instances=1, memories=1, tables=0, table_elements=0)
    store.set_fuel(FUEL)
    exports = w.Instance(store, module, []).exports(store)
    memory = exports.get("memory")
    choose = exports.get("choose")
    if not isinstance(memory, w.Memory) or not isinstance(choose, w.Func):
        raise ValueError("Module must export linear `memory` and `choose`")
    sig = choose.type(store)
    if sig.params != [w.ValType.i32(), w.ValType.i32()] or sig.results != [w.ValType.i32()]:
        raise ValueError("Expected signature choose(i32, i32) -> i32")

    def step(x: Any) -> list[int]:
        vals = [float(v) for v in x]
        if len(vals) != WIDTH:
            raise ValueError("Expected 40 observation floats")
        memory.write(store, struct.pack("<40f", *vals))
        act = choose(store, int(round(vals[0])), WIDTH)
        if type(act) is not int or not 0 <= act < 8:
            raise ValueError("Invalid action code")
        return [act, FUEL - int(store.get_fuel())]

    return step


def main() -> None:
    if version("wasmtime") != RUNTIME:
        raise ValueError(f"Expected wasmtime {RUNTIME}")
    print(hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), flush=True)
    blob = base64.b64decode(sys.stdin.buffer.readline(4 * LIMIT // 3 + 2).strip(), validate=True)
    engine, module = compile_agent(blob)
    step_fn: Callable[[Any], list[int]] | None = None
    for line in sys.stdin:
        start, x = json.loads(line)
        if start or step_fn is None:
            step_fn = instance(engine, module)
        print(json.dumps(step_fn(x)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("rejected", flush=True)
        sys.exit(2)
