"""Pre-registered collection, permutation-invariant observation audit, locking, and blind test scoring."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from lab import accuracy
from records import exclusive, staging

from ..engine import training
from ..judge import once
from ..longrun.engine import build as build_network
from ..protocol import identity, load, require, sha
from ..v10.package import release as check_v10_release
from ..v3.observe import probe as canonical_probe
from ..v7.engine import setup
from .branches import build, replay
from .learn import load_agents
from .protocol import PRIVATE, grid, schedules, spec
from .spec import PUBLIC, CaseSpec
from .stats import summarize
from .telemetry import canonical_order, compute_paid_telemetry, shuffled_snapshot


def paths(root: Path, c: CaseSpec) -> tuple[Path, Path]:
    stem = root / "traces" / str(c["seed"])
    return stem.with_suffix(".json"), stem.with_suffix(".safetensors")


def register(root: Path, public: Path, device: str, create: bool) -> tuple[str, str]:
    check_v10_release()
    f = root / "registration.json"
    if create and not f.exists():
        require(
            not any((root / k).exists() for k in ("traces", "lock.json", "test"))
            and not (public / "leaderboard.json").exists(),
            "Registration must precede any formal trace collection or scoring",
        )
        if not (root / "key.json").exists():
            once(root / "key.json", secrets.token_hex(32))
    secret = load(root / "key.json")
    require(isinstance(secret, str) and len(secret) == 64, "Invalid private key format")
    cfg = spec(public, device, identity(secret))
    if create:
        once(f, cfg)
        once(public / "registration.json", cfg)
    require(load(f) == load(public / "registration.json") == cfg, "Registration drifted")
    print("Registered v1.1 study", identity(cfg), flush=True)
    return identity(cfg), secret


def audit(db: Any, obj: dict[str, Any], device: str) -> None:
    c: CaseSpec = obj["case"]
    trace = obj["record"]
    train_data = training(10, device)[0]
    net = build_network(c, device).eval()
    w_keys = list(net.state_dict())
    p_keys = [name for name, _ in net.named_parameters()]
    checked: set[str] = set()

    def read_group(prefix: str, names: list[str]) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {}
        for name in names:
            t_key = f"{prefix}.{name}"
            checked.add(t_key)
            v = db.get_tensor(t_key)
            require(
                v.dtype == torch.float32 and bool(torch.isfinite(v).all().item()),
                f"Corrupted snapshot tensor {t_key}",
            )
            state[name] = v
        return state

    # Reconstruct initial anchor from seed identically to DiagnoseEngine.__init__.
    from .engine import DiagnoseEngine

    eng_init = DiagnoseEngine(c, device, verify_permutation=False)
    anchor = eng_init.anchor
    del eng_init

    for i, z in enumerate(trace["signals"].values()):
        w_pre = read_group(f"n{i}.pre.w", w_keys)
        w_post = read_group(f"n{i}.post.w", w_keys)
        m1_pre = read_group(f"n{i}.pre.m1", p_keys)
        m1_post = read_group(f"n{i}.post.m1", p_keys)
        m2_pre = read_group(f"n{i}.pre.m2", p_keys)
        m2_post = read_group(f"n{i}.post.m2", p_keys)

        p_pre = canonical_probe(net, w_pre, train_data)
        p_post = canonical_probe(net, w_post, train_data)
        lr = float(z[12])
        paid = compute_paid_telemetry(
            c["arch"], anchor, w_pre, w_post, m1_pre, m1_post, m2_pre, m2_post, lr
        )
        sh_w, sh_m1, sh_m2 = shuffled_snapshot(w_post, m1_post, m2_post, c["arch"], c["seed"], i)
        sh_paid = compute_paid_telemetry(
            c["arch"], anchor, w_pre, sh_w, m1_pre, sh_m1, m2_pre, sh_m2, lr
        )
        require(
            z[:12] == [*p_post, *(round(b - a, 6) for a, b in zip(p_pre, p_post, strict=True))]
            and z[16:] == paid
            and paid == sh_paid
            and canonical_order(w_post, c["arch"], anchor)[0].numel() == 32
            and z[13] in (0, 1)
            and 1e-5 <= lr <= 0.0031,
            f"Observation & permutation audit failed at node {i}",
        )
    for i in range(len(trace["ends"])):
        net.load_state_dict(read_group(f"e{i}", w_keys))
    require(checked == set(db.keys()), "Untracked tensors found in safetensors archive")


def trace_all(
    root: Path,
    seal_id: str,
    secret: str,
    agents: dict[str, Any],
    device: str,
    create: bool,
    refresh: bool,
) -> tuple[str, list[dict[str, Any]]]:
    files: list[str] = []
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(grid(), 1):
        f, w = paths(root, c)
        plans = schedules(c, secret)
        if create and not f.exists():
            t0 = time.monotonic()
            obj, weights = build(c, plans, agents, device)
            w.parent.mkdir(parents=True, exist_ok=True)
            with staging(w) as tmp:
                save_file(weights, str(tmp), metadata={"binding": identity([seal_id, obj])})
                with safe_open(tmp, framework="pt") as db:
                    require(
                        set(db.keys()) == set(weights)
                        and all(torch.equal(val, db.get_tensor(k)) for k, val in weights.items()),
                        "Safetensors write-readback round-trip failed",
                    )
            del weights
            once(
                f,
                {
                    "study": seal_id,
                    "obj": obj,
                    "weights": sha(w),
                    "seconds": time.monotonic() - t0,
                },
            )
        row = load(f)
        obj = row["obj"]
        require(
            row["study"] == seal_id and obj["case"] == c and row["weights"] == sha(w),
            "Checkpoint binding mismatch",
        )
        replay(obj, plans, agents)
        with safe_open(w, framework="pt") as db:
            require(db.metadata() == {"binding": identity([seal_id, obj])}, "Unbound safetensors")
            if refresh or (create and not (root / "lock.json").exists()):
                audit(db, obj, device)
        files.append(sha(f))
        rows.append(obj)
        print(
            f"Trace {idx:02d}/{len(grid())} {c['arch']:11s} ends={len(obj['record']['ends']):2d} {row['seconds']:.2f}s",
            flush=True,
        )
    lock_doc = {"study": seal_id, "traces": files}
    if create:
        once(root / "lock.json", lock_doc)
    require(load(root / "lock.json") == lock_doc, "Decision commitment changed")
    print("Locked formal decisions", identity(lock_doc), flush=True)
    return identity(lock_doc), rows


@torch.inference_mode()
def score_test(
    root: Path,
    lock_id: str,
    rows: list[dict[str, Any]],
    device: str,
    create: bool,
    refresh: bool,
) -> str:
    from ..checkpoints import heldout

    images = None
    for idx, r in enumerate(rows, 1):
        c: CaseSpec = r["case"]
        f = root / "test" / f"{c['seed']}.json"
        if refresh or (create and not f.exists()):
            if images is None:
                images = heldout(10, device)
                require(len(images[1]) == 10000, "Unexpected CIFAR-10 test split size")
            net = build_network(c, device).eval()
            counts: list[int] = []
            with safe_open(paths(root, c)[1], framework="pt") as db:
                for j in range(len(r["record"]["ends"])):
                    net.load_state_dict(
                        {name: db.get_tensor(f"e{j}.{name}") for name in net.state_dict()}
                    )
                    counts.append(round(accuracy(net, images, 256) * 100))
            once(f, {"counts": counts, "id": identity([lock_id, c, counts])})
            print(f"Scored held-out seed {idx:02d}/{len(rows)}", flush=True)
        obj = load(f)
        r["counts"] = obj["counts"]
        require(obj["id"] == identity([lock_id, c, r["counts"]]), "Held-out test count drift")
    return identity([r["counts"] for r in rows])


def run(action: str, root: Path = PRIVATE, public: Path = PUBLIC, device: str = "mps") -> None:
    require(
        not root.resolve().is_relative_to(public.resolve())
        and not public.resolve().is_relative_to(root.resolve()),
        "Public and private directories must be disjoint",
    )
    os.umask(0o077)
    setup(device)
    with exclusive(root / ".judge.lock"):
        agents = load_agents(public)
        create = action == "run"
        refresh = action == "audit"
        seal_id, secret = register(root, public, device, create)
        lock_id, rows = trace_all(root, seal_id, secret, agents, device, create, refresh)
        proof_id = score_test(root, lock_id, rows, device, create, refresh)
        board = {
            "registered": seal_id,
            "lock": lock_id,
            "proof": proof_id,
            "signals": sum(len(r["record"]["signals"]) for r in rows),
            "endpoints": sum(len(r["counts"]) for r in rows),
            **summarize(rows),
        }
        if create:
            once(public / "leaderboard.json", board)
        require(board == load(public / "leaderboard.json"), "Published v1.1 leaderboard mismatch")
        print(
            "Verified v1.1 primary:",
            board["success"],
            "vs keep:",
            board["contrasts"]["keep"]["mean"],
            "vs weight_undo:",
            board["contrasts"]["weight_undo"]["mean"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "check", "audit"))
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--root", type=Path, default=PRIVATE)
    p.add_argument("--public", type=Path, default=PUBLIC)
    run(**vars(p.parse_args()))
