"""Compile multi-output ExtraTrees, active VoI gate, rules, and DQN actors to standalone Wasm."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
from typing import Any

import wasmtime as w

from ..protocol import require
from .env import DiagnoseEnv
from .learn import (
    FREE_FEAT_COLS,
    PAID_FEAT_COLS,
    decide,
    load_agents,
)
from .spec import ARCHS, CHANGES, HERE, PUBLIC
from .worker import LIMIT, compile_agent, instance

EXAMPLES: Path = HERE / "examples"
NAMES: tuple[str, ...] = (
    "keep",
    "free_probe",
    "weight_undo",
    "fixed_forest",
    "active_forest",
    "dqn",
    "stop",
)


def _pack_forest(forest: list[list[list[Any]]], n_out: int) -> tuple[bytes, int]:
    buf = bytearray()
    for tree in forest:
        n_nodes = len(tree)
        require(0 < n_nodes <= 255, "Tree exceeds u8 node index capacity")
        for idx, node in enumerate(tree):
            f_idx = int(node[0])
            hdr_count = n_nodes if idx == 0 else 0
            if f_idx < 0:
                vals = list(node[1])
                padded = (vals + [0.0] * 5)[:5]
                require(len(vals) == n_out, "Leaf output width mismatch")
                buf.extend(struct.pack("<bBBB5f", -1, 0, 0, hdr_count, *padded))
            else:
                thresh = float(node[1])
                left = int(node[2])
                right = int(node[3])
                buf.extend(struct.pack("<bBBBd12x", f_idx, left, right, hdr_count, thresh))
    return bytes(buf), len(forest)


def _pack_gates(gates: dict[str, list[float]]) -> bytes:
    buf = bytearray()
    for arch in ARCHS:
        vals = gates[arch]
        require(len(vals) == 7, "Expected 7 calibrated thresholds per architecture")
        buf.extend(struct.pack("<7d", *vals))
    return bytes(buf)


def compile_forest_wasm(agents: dict[str, Any], *, active: bool) -> bytes:
    gates = agents["gates"]
    forests = agents["forests"]

    gate_bytes = _pack_gates(gates)
    free_bytes, n_free = _pack_forest(forests["free_forest"], len(CHANGES))
    paid_bytes, n_paid = _pack_forest(forests["paid_forest"], len(CHANGES))
    voi_bytes, n_voi = _pack_forest(forests["voi_forest"], 1)
    require(n_free == n_paid == n_voi == 32, "Expected 32 trees per forest")

    blob = bytearray()
    off_gates = 1024 + len(blob)
    blob.extend(gate_bytes)
    off_free_cols = 1024 + len(blob)
    blob.extend(struct.pack(f"<{len(FREE_FEAT_COLS)}B", *FREE_FEAT_COLS))
    off_paid_cols = 1024 + len(blob)
    blob.extend(struct.pack(f"<{len(PAID_FEAT_COLS)}B", *PAID_FEAT_COLS))
    off_actions = 1024 + len(blob)
    blob.extend(struct.pack(f"<{len(CHANGES)}i", *CHANGES))
    while (1024 + len(blob)) % 8 != 0:
        blob.append(0)
    off_free_forest = 1024 + len(blob)
    blob.extend(free_bytes)
    off_paid_forest = 1024 + len(blob)
    blob.extend(paid_bytes)
    off_voi_forest = 1024 + len(blob)
    blob.extend(voi_bytes)

    require(1024 + len(blob) <= LIMIT, "Compiled forest data exceeds 192 KiB Wasm memory")
    encoded = "".join(f"\\{b:02x}" for b in blob)

    query_block = (
        "(if (i32.or (i32.eq (local.get $t) (i32.const 1)) (i32.eq (local.get $t) (i32.const 4))) "
        "(then (return (i32.const 2))))"
        if not active
        else f"""
            (if (i32.ge_s (local.get $q) (i32.sub (i32.const 6) (local.get $t)))
              (then (return (i32.const 2))))
            (call $gather (i32.const {off_free_cols}) (i32.const {len(FREE_FEAT_COLS)}))
            (call $eval_forest (i32.const {off_free_forest}) (i32.const 5) (i32.const 704))
            (call $prepare_voi (local.get $t) (local.get $falarm))
            (call $eval_forest (i32.const {off_voi_forest}) (i32.const 1) (i32.const 640))
            (local.set $voi (f64.load (i32.const 640)))
            (if (local.get $falarm)
              (then (if (f64.gt (local.get $voi) (f64.const 0.25)) (then (return (i32.const 2)))))
              (else (if (i32.and (f64.gt (local.get $voi) (f64.const -0.02))
                                 (i32.or (i32.ge_s (local.get $t) (i32.const 1))
                                         (f64.gt (local.get $voi) (f64.const 0.05))))
                      (then (return (i32.const 2))))))"""
    )

    wat = f"""(module
      (memory (export "memory") 3 3)
      (data (i32.const 1024) "{encoded}")

      (func $arch_idx (result i32)
        (local $i i32) (local $best i32) (local $bv f32) (local $v f32)
        (local.set $bv (f32.load (i32.const 116)))
        (local.set $i (i32.const 1))
        (loop $lp
          (local.set $v (f32.load (i32.add (i32.const 116) (i32.mul (local.get $i) (i32.const 4)))))
          (if (f32.gt (local.get $v) (local.get $bv))
            (then (local.set $bv (local.get $v)) (local.set $best (local.get $i))))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $lp (i32.lt_u (local.get $i) (i32.const 4))))
        (local.get $best))

      (func $th (param $arch i32) (param $k i32) (result f64)
        (f64.load (i32.add (i32.const {off_gates})
          (i32.add (i32.mul (local.get $arch) (i32.const 56)) (i32.mul (local.get $k) (i32.const 8))))))

      (func $free_alarm (param $arch i32) (result i32)
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 44))) (call $th (local.get $arch) (i32.const 0)))
          (then (return (i32.const 1))))
        (if (f32.lt (f32.load (i32.const 72)) (f32.const 0.5))
          (then
            (if (f64.gt (f64.promote_f32 (f32.load (i32.const 80))) (call $th (local.get $arch) (i32.const 1)))
              (then (return (i32.const 1))))))
        (i32.const 0))

      (func $full_alarm (param $arch i32) (result i32)
        (if (call $free_alarm (local.get $arch)) (then (return (i32.const 1))))
        (if (f32.le (f32.load (i32.const 16)) (f32.const 0.5)) (then (return (i32.const 0))))
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 92))) (call $th (local.get $arch) (i32.const 2)))
          (then (return (i32.const 1))))
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 96))) (call $th (local.get $arch) (i32.const 3)))
          (then (return (i32.const 1))))
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 104))) (call $th (local.get $arch) (i32.const 4)))
          (then (return (i32.const 1))))
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 108))) (call $th (local.get $arch) (i32.const 5)))
          (then (return (i32.const 1))))
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 112))) (call $th (local.get $arch) (i32.const 6)))
          (then (return (i32.const 1))))
        (i32.const 0))

      (func $gather (param $cols_ptr i32) (param $n i32)
        (local $i i32) (local $col i32)
        (loop $lp
          (local.set $col (i32.load8_u (i32.add (local.get $cols_ptr) (local.get $i))))
          (f64.store (i32.add (i32.const 256) (i32.mul (local.get $i) (i32.const 8)))
            (f64.promote_f32 (f32.load (i32.mul (local.get $col) (i32.const 4)))))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $lp (i32.lt_u (local.get $i) (local.get $n)))))

      (func $eval_forest (param $ptr i32) (param $nout i32) (param $dst i32)
        (local $j i32) (local $t i32) (local $cnt i32) (local $node i32) (local $f i32) (local $addr i32)
        (loop $clr
          (f64.store (i32.add (local.get $dst) (i32.mul (local.get $j) (i32.const 8))) (f64.const 0))
          (local.set $j (i32.add (local.get $j) (i32.const 1)))
          (br_if $clr (i32.lt_u (local.get $j) (local.get $nout))))
        (loop $trees
          (local.set $cnt (i32.load8_u offset=3 (local.get $ptr)))
          (local.set $node (local.get $ptr))
          (block $leaf
            (loop $walk
              (local.set $f (i32.load8_s (local.get $node)))
              (br_if $leaf (i32.lt_s (local.get $f) (i32.const 0)))
              (if (f64.le (f64.load (i32.add (i32.const 256) (i32.mul (local.get $f) (i32.const 8))))
                          (f64.load offset=4 (local.get $node)))
                (then (local.set $node (i32.add (local.get $ptr)
                  (i32.mul (i32.load8_u offset=1 (local.get $node)) (i32.const 24)))))
                (else (local.set $node (i32.add (local.get $ptr)
                  (i32.mul (i32.load8_u offset=2 (local.get $node)) (i32.const 24))))))
              (br $walk)))
          (local.set $j (i32.const 0))
          (loop $acc
            (local.set $addr (i32.add (local.get $dst) (i32.mul (local.get $j) (i32.const 8))))
            (f64.store (local.get $addr)
              (f64.add (f64.load (local.get $addr))
                (f64.promote_f32 (f32.load (i32.add (i32.add (local.get $node) (i32.const 4))
                  (i32.mul (local.get $j) (i32.const 4)))))))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br_if $acc (i32.lt_u (local.get $j) (local.get $nout))))
          (local.set $ptr (i32.add (local.get $ptr) (i32.mul (local.get $cnt) (i32.const 24))))
          (local.set $t (i32.add (local.get $t) (i32.const 1)))
          (br_if $trees (i32.lt_u (local.get $t) (i32.const 32))))
        (local.set $j (i32.const 0))
        (loop $avg
          (local.set $addr (i32.add (local.get $dst) (i32.mul (local.get $j) (i32.const 8))))
          (f64.store (local.get $addr) (f64.div (f64.load (local.get $addr)) (f64.const 32)))
          (local.set $j (i32.add (local.get $j) (i32.const 1)))
          (br_if $avg (i32.lt_u (local.get $j) (local.get $nout)))))

      (func $best_remedy (param $dst i32) (result i32)
        (local $j i32) (local $best i32) (local $bv f64) (local $v f64)
        (local.set $bv (f64.load (local.get $dst)))
        (local.set $j (i32.const 1))
        (loop $lp
          (local.set $v (f64.load (i32.add (local.get $dst) (i32.mul (local.get $j) (i32.const 8)))))
          (if (f64.gt (local.get $v) (local.get $bv))
            (then (local.set $bv (local.get $v)) (local.set $best (local.get $j))))
          (local.set $j (i32.add (local.get $j) (i32.const 1)))
          (br_if $lp (i32.lt_u (local.get $j) (i32.const 5))))
        (i32.load (i32.add (i32.const {off_actions}) (i32.mul (local.get $best) (i32.const 4)))))

      (func $prepare_voi (param $t i32) (param $falarm i32)
        (local $j i32) (local $top1 f64) (local $top2 f64) (local $v f64) (local $q f64) (local $rem f64)
        (local.set $top1 (f64.const -1e9))
        (local.set $top2 (f64.const -1e9))
        (loop $mx
          (local.set $v (f64.load (i32.add (i32.const 704) (i32.mul (local.get $j) (i32.const 8)))))
          (if (f64.gt (local.get $v) (local.get $top1))
            (then (local.set $top2 (local.get $top1)) (local.set $top1 (local.get $v)))
            (else (if (f64.gt (local.get $v) (local.get $top2)) (then (local.set $top2 (local.get $v))))))
          (local.set $j (i32.add (local.get $j) (i32.const 1)))
          (br_if $mx (i32.lt_u (local.get $j) (i32.const 5))))
        (local.set $q (f64.promote_f32 (f32.load (i32.const 8))))
        (local.set $rem (f64.convert_i32_s (i32.sub (i32.const 6) (local.get $t))))
        (f64.store (i32.const 256) (f64.convert_i32_s (local.get $t)))
        (f64.store (i32.const 264) (local.get $q))
        (f64.store (i32.const 272) (f64.div (local.get $q) (local.get $rem)))
        (f64.store (i32.const 280) (f64.promote_f32 (f32.load (i32.const 12))))
        (f64.store (i32.const 288) (f64.convert_i32_s (local.get $falarm)))
        (f64.store (i32.const 296) (local.get $top1))
        (f64.store (i32.const 304) (f64.sub (local.get $top1) (local.get $top2)))
        (local.set $j (i32.const 0))
        (loop $cp
          (f64.store (i32.add (i32.const 312) (i32.mul (local.get $j) (i32.const 8)))
            (f64.promote_f32 (f32.load (i32.mul (i32.add (local.get $j) (i32.const 5)) (i32.const 4)))))
          (local.set $j (i32.add (local.get $j) (i32.const 1)))
          (br_if $cp (i32.lt_u (local.get $j) (i32.const 16))))
        (f64.store (i32.const 440) (f64.promote_f32 (f32.load (i32.const 144))))
        (f64.store (i32.const 448) (f64.promote_f32 (f32.load (i32.const 148))))
        (f64.store (i32.const 456) (f64.promote_f32 (f32.load (i32.const 156)))))

      (func (export "choose") (param $t i32) (param $width i32) (result i32)
        (local $arch i32) (local $q i32) (local $paid i32) (local $falarm i32) (local $voi f64)
        (if (i32.ne (local.get $width) (i32.const 40)) (then unreachable))
        (local.set $arch (call $arch_idx))
        (local.set $q (i32.trunc_f32_s (f32.add (f32.load (i32.const 8)) (f32.const 0.5))))
        (local.set $paid (f32.gt (f32.load (i32.const 16)) (f32.const 0.5)))
        (local.set $falarm (call $free_alarm (local.get $arch)))

        (if (i32.and (i32.eqz (local.get $paid)) (i32.gt_s (local.get $q) (i32.const 0)))
          (then {query_block}))

        (if (local.get $paid)
          (then
            (if (i32.eqz (call $full_alarm (local.get $arch))) (then (return (i32.const 0))))
            (call $gather (i32.const {off_paid_cols}) (i32.const {len(PAID_FEAT_COLS)}))
            (call $eval_forest (i32.const {off_paid_forest}) (i32.const 5) (i32.const 640))
            (return (call $best_remedy (i32.const 640)))))

        (if (i32.eqz (local.get $falarm)) (then (return (i32.const 0))))
        (call $gather (i32.const {off_free_cols}) (i32.const {len(FREE_FEAT_COLS)}))
        (call $eval_forest (i32.const {off_free_forest}) (i32.const 5) (i32.const 640))
        (call $best_remedy (i32.const 640))))
    """
    binary = bytes(w.wat2wasm(wat))
    require(len(binary) <= LIMIT, "Compiled forest Wasm exceeds 192 KiB limit")
    return binary


def compile_rule_wasm(gates: dict[str, list[float]], *, paid_weight: bool) -> bytes:
    gate_bytes = _pack_gates(gates)
    encoded = "".join(f"\\{b:02x}" for b in gate_bytes)
    query_snippet = (
        """(if (i32.and (f32.le (f32.load (i32.const 16)) (f32.const 0.5))
                        (i32.and (f32.gt (f32.load (i32.const 8)) (f32.const 0.5))
                                 (i32.or (i32.eq (local.get $t) (i32.const 1))
                                         (i32.eq (local.get $t) (i32.const 4)))))
             (then (return (i32.const 2))))"""
        if paid_weight
        else ""
    )
    weight_snippet = (
        """(if (f32.gt (f32.load (i32.const 16)) (f32.const 0.5))
             (then
               (if (f64.gt (f64.promote_f32 (f32.load (i32.const 92)))
                           (f64.load (i32.add (local.get $base) (i32.const 16))))
                 (then (return (i32.const 1))))
               (if (f64.gt (f64.promote_f32 (f32.load (i32.const 96)))
                           (f64.load (i32.add (local.get $base) (i32.const 24))))
                 (then (return (i32.const 1))))))"""
        if paid_weight
        else ""
    )
    wat = f"""(module
      (memory (export "memory") 1 1)
      (data (i32.const 1024) "{encoded}")
      (func (export "choose") (param $t i32) (param $width i32) (result i32)
        (local $i i32) (local $arch i32) (local $bv f32) (local $v f32) (local $base i32)
        (if (i32.ne (local.get $width) (i32.const 40)) (then unreachable))
        (local.set $bv (f32.load (i32.const 116)))
        (local.set $i (i32.const 1))
        (loop $lp
          (local.set $v (f32.load (i32.add (i32.const 116) (i32.mul (local.get $i) (i32.const 4)))))
          (if (f32.gt (local.get $v) (local.get $bv))
            (then (local.set $bv (local.get $v)) (local.set $arch (local.get $i))))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br_if $lp (i32.lt_u (local.get $i) (i32.const 4))))
        (local.set $base (i32.add (i32.const 1024) (i32.mul (local.get $arch) (i32.const 56))))
        {query_snippet}
        (if (f64.gt (f64.promote_f32 (f32.load (i32.const 44))) (f64.load (local.get $base)))
          (then (return (i32.const 1))))
        (if (f32.lt (f32.load (i32.const 72)) (f32.const 0.5))
          (then
            (if (f64.gt (f64.promote_f32 (f32.load (i32.const 80)))
                        (f64.load (i32.add (local.get $base) (i32.const 8))))
              (then (return (i32.const 1))))))
        {weight_snippet}
        (i32.const 0)))
    """
    return bytes(w.wat2wasm(wat))


def compile_dqn_wasm(actor: dict[str, Any]) -> bytes:
    require(actor["method"] == "dqn", "Expected ReLU DQN actor")
    body = [
        '(module (memory (export "memory") 1 1) (func (export "choose") (param i32 i32) (result i32) (local $v f32) (local $best i32)'
    ]
    start = 512
    for i, (m, s) in enumerate(zip(actor["std"]["mean"], actor["std"]["scale"], strict=True)):
        body.append(
            f"i32.const {start + 4 * i} i32.const {4 * i} f32.load f64.promote_f32 "
            f"f64.const {m} f64.sub f64.const {s} f64.div f64.const -6 f64.max f64.const 6 f64.min "
            "f32.demote_f64 f32.store"
        )
    for j, (weights, biases) in enumerate(actor["layers"]):
        for k, (row, bias) in enumerate(zip(weights, biases, strict=True)):
            body.append(f"i32.const {start + 512 + 4 * k} f32.const 0")
            for i, val in enumerate(row):
                body.append(f"i32.const {start + 4 * i} f32.load f32.const {val} f32.mul f32.add")
            body.append(f"f32.const {bias} f32.add")
            if j + 1 < len(actor["layers"]):
                body.append("f32.const 0 f32.max")
            body.append("f32.store")
        start += 512
    body.append(f"i32.const {start} f32.load local.set $v")
    for i in range(1, 8):
        body.append(
            f"i32.const {start + i * 4} f32.load local.get $v f32.gt if "
            f"i32.const {i} local.set $best i32.const {start + i * 4} f32.load local.set $v end"
        )
    body.append("local.get $best))")
    return bytes(w.wat2wasm("\n".join(body)))


def exports(agents: dict[str, Any]) -> dict[str, bytes]:
    gates = agents["gates"]
    return {
        "keep": bytes(w.wat2wasm((EXAMPLES / "keep.wat").read_text())),
        "stop": bytes(w.wat2wasm((EXAMPLES / "stop.wat").read_text())),
        "free_probe": compile_rule_wasm(gates, paid_weight=False),
        "weight_undo": compile_rule_wasm(gates, paid_weight=True),
        "fixed_forest": compile_forest_wasm(agents, active=False),
        "active_forest": compile_forest_wasm(agents, active=True),
        "dqn": compile_dqn_wasm(agents["actors"]["dqn811"]),
    }


def verify(public: Path = PUBLIC, examples: Path = EXAMPLES, write: bool = False) -> int:
    agents = load_agents(public)
    blobs = exports(agents)
    for name, blob in blobs.items():
        f = examples / f"{name}.wasm"
        if write and not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(blob)
        require(f.read_bytes() == blob, f"Compiled Wasm drifted from bound policy: {name}")
    programs = {k: compile_agent(v) for k, v in blobs.items()}
    checked = 0
    for split in ("train", "dev"):
        env = DiagnoseEnv(split=split, public=public)
        for i in range(len(env.tasks)):
            for k in NAMES:
                step_fn = instance(*programs[k])
                x, _ = env.reset(options={"index": i})
                while True:
                    act, _ = step_fn(x)
                    py_key = "dqn811" if k == "dqn" else k
                    expected = 7 if k == "stop" else decide(py_key, x, agents)
                    require(
                        act == expected,
                        f"Wasm vs Python action mismatch on {k} split={split} ep={i}: {act} != {expected}",
                    )
                    checked += 1
                    x, _, d, _, _ = env.step(act)
                    if d:
                        break
        env.close()
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--examples", type=Path, default=EXAMPLES)
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    print("Verified v1.1 portable Wasm decisions:", verify(a.public, a.examples, a.write))
