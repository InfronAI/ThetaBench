"""Owner-only training, independent observation audit, action commitment, test and rescore."""

import argparse
import os
import secrets
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lab import accuracy
from records import exclusive, staging

from ..engine import training
from ..judge import once
from ..longrun.engine import build as network
from ..protocol import identity, load, require, sha
from ..v3.observe import probe
from ..v4.sense import displacement
from ..v7.engine import setup
from ..v7.package import build as previous
from .branches import build, replay
from .learn import load_agents
from .protocol import PRIVATE, grid, schedules, spec
from .stats import summarize
from .trees import PUBLIC


def paths(root, c):
    stem = root / "traces" / str(c["seed"])
    return stem.with_suffix(".json"), stem.with_suffix(".safetensors")


def register(root, public, device, create):
    previous()
    f = root / "registration.json"
    if create and not f.exists():
        require(
            not any((root / k).exists() for k in ("traces", "lock.json", "test"))
            and not (public / "leaderboard.json").exists(),
            "Register before collecting",
        )
        if not (root / "key.json").exists():
            once(root / "key.json", secrets.token_hex(32))
    secret = load(root / "key.json")
    require(isinstance(secret, str) and len(secret) == 64, "Invalid random source")
    cfg = spec(public, device, identity(secret))
    if create:
        once(f, cfg)
        once(public / "registration.json", cfg)
    require(load(f) == load(public / "registration.json") == cfg, "Changed registration")
    print("Registered", identity(cfg), flush=True)
    return identity(cfg), secret


def audit(db, obj, device):
    c = obj["case"]
    trace = obj["record"]
    train = training(10, device)[0]
    net = network(c, device).eval()
    keys = list(net.state_dict())
    checked = set()

    def read(prefix):
        state = {}
        for name in keys:
            path = f"{prefix}.{name}"
            checked.add(path)
            v = db.get_tensor(path)
            require(v.dtype == torch.float32 and torch.isfinite(v).all().item(), "Invalid snapshot")
            state[name] = v
        return state

    for i, z in enumerate(trace["signals"].values()):
        a, b = read(f"n{i}.pre"), read(f"n{i}.post")
        x, y = probe(net, a, train), probe(net, b, train)
        require(
            z[:12] == [*y, *(v - u for u, v in zip(x, y, strict=True))]
            and z[14:] == displacement(a, b)
            and z[12] in (0.003, 0.0015)
            and z[13] in (0, 1),
            "Observation audit failed",
        )
    for i in range(len(trace["ends"])):
        net.load_state_dict(read(f"e{i}"))
    require(checked == set(db.keys()), "Untracked model")


def trace(root, seal, key, agents, device, create, refresh):
    files = []
    rows = []
    for i, c in enumerate(grid(), 1):
        f, w = paths(root, c)
        plans = schedules(c, key)
        if create and not f.exists():
            started = time.monotonic()
            obj, weights = build(c, plans, agents, device)
            with staging(w) as tmp:
                save_file(weights, str(tmp), metadata={"binding": identity([seal, obj])})
                with safe_open(tmp, framework="pt") as db:
                    require(
                        set(db.keys()) == set(weights)
                        and all(torch.equal(x, db.get_tensor(k)) for k, x in weights.items()),
                        "Snapshot write failure",
                    )
            del weights
            once(
                f,
                {
                    "study": seal,
                    "obj": obj,
                    "weights": sha(w),
                    "seconds": time.monotonic() - started,
                },
            )
        row = load(f)
        obj = row["obj"]
        require(
            row["study"] == seal and obj["case"] == c and row["weights"] == sha(w),
            "Stale checkpoint",
        )
        replay(obj, plans, agents)
        with safe_open(w, framework="pt") as db:
            require(db.metadata() == {"binding": identity([seal, obj])}, "Unbound trace")
            if refresh or (create and not (root / "lock.json").exists()):
                audit(db, obj, device)
        files.append(sha(f))
        rows.append(obj)
        print(
            "Trace", i, c["arch"], len(obj["record"]["ends"]), round(row["seconds"], 2), flush=True
        )
    lock = {"study": seal, "traces": files}
    if create:
        once(root / "lock.json", lock)
    require(load(root / "lock.json") == lock, "Changed commitment")
    print("Locked", identity(lock), flush=True)
    return identity(lock), rows


@torch.inference_mode()
def test(root, lock, rows, device, create, refresh):
    from ..checkpoints import heldout

    images = None
    for i, r in enumerate(rows, 1):
        c = r["case"]
        f = root / "test" / f"{c['seed']}.json"
        if refresh or (create and not f.exists()):
            if images is None:
                images = heldout(10, device)
                require(len(images[1]) == 10000, "Test size")
            net = network(c, device).eval()
            counts = []
            with safe_open(paths(root, c)[1], framework="pt") as db:
                for j in range(len(r["record"]["ends"])):
                    net.load_state_dict(
                        {name: db.get_tensor(f"e{j}.{name}") for name in net.state_dict()}
                    )
                    counts.append(round(accuracy(net, images, 256) * 100))
            once(f, {"counts": counts, "id": identity([lock, c, counts])})
            print("Test", i, flush=True)
        obj = load(f)
        r["counts"] = obj["counts"]
        require(obj["id"] == identity([lock, c, r["counts"]]), "Changed test scores")
    return identity([r["counts"] for r in rows])


def run(action, root, public, device):
    require(
        not root.resolve().is_relative_to(public.resolve())
        and not public.resolve().is_relative_to(root.resolve()),
        "Public and private data must be separate",
    )
    os.umask(0o077)
    setup(device)
    with exclusive(root / ".judge.lock"):
        agents = load_agents(public)
        create = action == "run"
        refresh = action == "audit"
        seal, key = register(root, public, device, create)
        lock, rows = trace(root, seal, key, agents, device, create, refresh)
        proof = test(root, lock, rows, device, create, refresh)
        board = {
            "registered": seal,
            "lock": lock,
            "proof": proof,
            "signals": sum(len(r["record"]["signals"]) for r in rows),
            "endpoints": sum(len(r["counts"]) for r in rows),
            **summarize(rows),
        }
        if create:
            once(public / "leaderboard.json", board)
        require(board == load(public / "leaderboard.json"), "Published scores differ")
        print("Verified", board["success"], board["contrasts"]["keep"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "check", "audit"))
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--root", type=Path, default=PRIVATE)
    p.add_argument("--public", type=Path, default=PUBLIC)
    run(**vars(p.parse_args()))
