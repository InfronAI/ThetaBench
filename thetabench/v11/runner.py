"""Trusted-side IPC runner for isolated Docker or subprocess Wasm execution."""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

from ..protocol import require, sha
from .env import DiagnoseEnv
from .image import HERE, image_id
from .spec import VALID_N
from .trees import rows
from .worker import FUEL, LIMIT

WORKER: Path = HERE / "worker.py"
TIMEOUT: int = 45


class Rejected(ValueError):
    pass


def runner_command(image: str | None, name: str) -> list[str]:
    if image is None:
        return [sys.executable, "-I", "-B", "-u", str(WORKER)]
    require(image.startswith("sha256:") and len(image) == 71, "Container image must be pinned by sha256 ID")
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--user=65534:65534",
        "--log-driver=none",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1",
        "--ulimit",
        "nofile=64:64",
        image,
    ]


class Pipe:
    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self.p = proc
        self.end = time.monotonic() + TIMEOUT
        self.buffer = b""
        assert proc.stdin is not None and proc.stdout is not None
        for stream in (proc.stdin, proc.stdout):
            os.set_blocking(stream.fileno(), False)

    def wait(self, write: bool) -> None:
        remaining = self.end - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Wasm worker timed out")
        assert self.p.stdin is not None and self.p.stdout is not None
        r, w, _ = select.select(
            [] if write else [self.p.stdout],
            [self.p.stdin] if write else [],
            [],
            remaining,
        )
        if not (r or w):
            raise TimeoutError("Wasm worker I/O timed out")

    def send(self, data: bytes) -> None:
        assert self.p.stdin is not None
        pending = memoryview(data + b"\n")
        while pending:
            self.wait(True)
            written = os.write(self.p.stdin.fileno(), pending)
            pending = pending[written:]

    def read(self) -> str:
        assert self.p.stdout is not None
        while b"\n" not in self.buffer:
            self.wait(False)
            block = os.read(self.p.stdout.fileno(), 512)
            if not block or len(self.buffer) + len(block) > 1024:
                raise RuntimeError("Worker transport terminated unexpectedly")
            self.buffer += block
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode().strip()


@contextmanager
def worker(blob: bytes, image: str | None) -> Iterator[Pipe]:
    if not 0 < len(blob) <= LIMIT:
        raise Rejected("Invalid Wasm module byte size")
    name = "theta-diagnose-" + secrets.token_hex(10)
    with tempfile.TemporaryDirectory(prefix="tb-v11-") as tmp:
        opts: dict[str, Any] = (
            {} if image else {"env": {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp}}
        )
        with subprocess.Popen(
            runner_command(image, name),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=tmp,
            bufsize=0,
            **opts,
        ) as proc:
            pipe = Pipe(proc)
            try:
                require(pipe.read() == sha(WORKER), "Worker SHA-256 handshake mismatch")
                pipe.send(base64.b64encode(blob))
                yield pipe
                assert proc.stdin is not None
                proc.stdin.close()
                if proc.wait(timeout=25) != 0:
                    raise RuntimeError("Worker exited with non-zero status")
            except BrokenPipeError as exc:
                if pipe.read() == "rejected":
                    raise Rejected("Submission rejected by Wasm sandbox") from exc
                raise RuntimeError("Worker pipe broken") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    if image is not None:
                        try:
                            subprocess.run(
                                ["docker", "rm", "-f", name],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=12,
                                check=False,
                            )
                        except subprocess.TimeoutExpired:
                            pass


def calculate(finals: list[dict[str, Any]], cases: list[dict[str, Any]], peak: int) -> dict[str, Any]:
    require(len(finals) > 0 and len(finals) == len(cases) and len(finals) % 2 == 0, "Unpaired episode finals")
    count = len(finals)
    healthy = finals[::2]
    hits = sum(int(bool(t["intervened"])) for t in healthy)
    by_ds: dict[str, list[int]] = {}
    for t, c in zip(finals, cases, strict=True):
        by_ds.setdefault(f"cifar{c['dataset']}", []).append(int(t["correct"]))
    return {
        "episodes": count,
        "accuracy": sum(int(t["correct"]) for t in finals) * 100.0 / (count * VALID_N),
        "dataset_accuracy": {
            ds: sum(vals) * 100.0 / (len(vals) * VALID_N) for ds, vals in sorted(by_ds.items())
        },
        "healthy_pct": hits * 100.0 / len(healthy),
        "eligible": 10 * hits <= len(healthy),
        "queries": sum(len(t["inspected"]) for t in finals) / count,
        "interventions": sum(len(t["interventions"]) for t in finals) / count,
        "stops": sum(int(bool(t["early_stop"])) for t in finals),
        "refused": sum(int(t["refused"]) for t in finals),
        "updates": sum(int(t["updates"]) for t in finals) / count,
        "retained": sum(int(t["retained"]) for t in finals) / count,
        "peak_fuel": peak,
    }


def evaluate(
    blob: bytes, episodes: list[dict[str, Any]], image: str | None = None
) -> dict[str, Any]:
    env = DiagnoseEnv.from_rows(episodes)
    finals: list[dict[str, Any]] = []
    peak = 0
    seen: dict[tuple[bytes, ...], int] = {}
    with worker(blob, image) as pipe:
        for i, row in enumerate(episodes):
            require(
                (row["case"]["events"] == ["ok"] * 6) == (i % 2 == 0)
                and row["case"]["seed"] == episodes[(i // 2) * 2]["case"]["seed"],
                "Season episodes must be healthy/faulty pairs",
            )
            x, _ = env.reset(options={"index": i})
            history: tuple[bytes, ...] = ()
            for step_idx in range(8):
                history += (x.tobytes(),)
                pipe.send(json.dumps([step_idx == 0, x.tolist()], allow_nan=False).encode())
                line = pipe.read()
                if line == "rejected":
                    raise Rejected("Rejected submission")
                act, fuel = json.loads(line)
                if (
                    type(act) is not int
                    or not 0 <= act < 8
                    or type(fuel) is not int
                    or not 0 <= fuel <= FUEL
                    or seen.setdefault(history, act) != act
                ):
                    raise Rejected("Invalid or non-deterministic worker action")
                peak = max(peak, fuel)
                x, _, d, _, info = env.step(act)
                if d:
                    finals.append(info)
                    break
            else:
                raise Rejected("Episode call limit exceeded")
    env.close()
    return calculate(finals, [r["case"] for r in episodes], peak)


def file_blob(path: Path) -> bytes:
    with path.open("rb") as f:
        blob = f.read(LIMIT + 1)
    require(0 < len(blob) <= LIMIT, "Policy module must be <= 192 KiB")
    return blob


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("agent", type=Path)
    p.add_argument("--container", action="store_true")
    a = p.parse_args()
    raw = file_blob(a.agent)
    print(
        json.dumps(
            {
                "agent": hashlib.sha256(raw).hexdigest(),
                "split": "dev",
                **evaluate(raw, rows("dev"), image_id() if a.container else None),
            },
            indent=2,
        )
    )
