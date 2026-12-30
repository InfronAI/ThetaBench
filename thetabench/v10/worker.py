"""Standalone Wasm host. No WASI, no imports, one new store per episode."""

import base64
import hashlib
import json
import struct
import sys
from importlib.metadata import version
from pathlib import Path

import wasmtime as w

LIMIT = 196608
FUEL = 500000
WIDTH = 36
RUNTIME = "51.0.0"


def compile_agent(blob):
    if not (0 < len(blob) <= LIMIT and blob[:8] == b"\0asm\1\0\0\0"):
        raise ValueError("Binary Wasm required")
    cfg = w.Config()
    cfg.consume_fuel = True
    cfg.parallel_compilation = False
    engine = w.Engine(cfg)
    module = w.Module(engine, blob)
    if module.imports:
        raise ValueError("Imports not supported")
    return engine, module


def instance(engine, module):
    store = w.Store(engine)
    store.set_limits(memory_size=LIMIT, instances=1, memories=1, tables=0, table_elements=0)
    store.set_fuel(FUEL)
    exports = w.Instance(store, module, []).exports(store)
    memory, choose = exports["memory"], exports["choose"]
    if not isinstance(memory, w.Memory) or not isinstance(choose, w.Func):
        raise ValueError("Missing exports")
    sig = choose.type(store)
    if sig.params != [w.ValType.i32(), w.ValType.i32()] or sig.results != [w.ValType.i32()]:
        raise ValueError("Wrong choose signature")

    def step(x):
        memory.write(store, struct.pack("<36f", *x))
        a = choose(store, int(x[0]), WIDTH)
        if type(a) is not int or not 0 <= a < 8:
            raise ValueError("Invalid decision")
        return [a, FUEL - store.get_fuel()]

    return step


def main():
    if version("wasmtime") != RUNTIME:
        raise ValueError("Wrong Wasmtime")
    print(hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), flush=True)
    blob = base64.b64decode(sys.stdin.buffer.readline(4 * LIMIT // 3 + 2).strip(), validate=True)
    engine, module = compile_agent(blob)
    step = None
    for line in sys.stdin:
        start, x = json.loads(line)
        if start:
            step = instance(engine, module)
        print(json.dumps(step(x)), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("rejected", flush=True)
        sys.exit(2)
