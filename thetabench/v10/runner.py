"""Trusted-side IPC. Send a fresh episode flag and one visible vector per request."""

import argparse
import base64
import hashlib
import json
import os
import secrets
import select
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ..protocol import require, sha
from ..v8.env import Control
from ..v8.trees import rows
from .image import HERE, image_id
from .worker import FUEL, LIMIT

WORKER = HERE / "worker.py"
TIMEOUT = 45


class Rejected(ValueError):
    pass


def runner_command(image, name):
    if image is None:
        return [sys.executable, "-I", "-B", "-u", str(WORKER)]
    require(image.startswith("sha256:") and len(image) == 71, "Pin the worker by ID")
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
    def __init__(self, p):
        self.p = p
        self.end = time.monotonic() + TIMEOUT
        self.buffer = b""
        for stream in (p.stdin, p.stdout):
            os.set_blocking(stream.fileno(), False)

    def wait(self, write):
        remaining = self.end - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        r, w, _ = select.select(
            [] if write else [self.p.stdout], [self.p.stdin] if write else [], [], remaining
        )
        if not (r or w):
            raise TimeoutError

    def send(self, data):
        pending = memoryview(data + b"\n")
        while pending:
            self.wait(True)
            pending = pending[os.write(self.p.stdin.fileno(), pending) :]

    def read(self):
        while b"\n" not in self.buffer:
            self.wait(False)
            block = os.read(self.p.stdout.fileno(), 512)
            if not block or len(self.buffer) + len(block) > 1024:
                raise RuntimeError("Worker transport stopped")
            self.buffer += block
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode().strip()


@contextmanager
def worker(blob, image):
    if not 0 < len(blob) <= LIMIT:
        raise Rejected("Wrong module size")
    name = "theta-control-" + secrets.token_hex(10)
    with tempfile.TemporaryDirectory(prefix="tb-control-") as tmp:
        options = {} if image else {"env": {"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp}}
        with subprocess.Popen(
            runner_command(image, name),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=tmp,
            bufsize=0,
            **options,
        ) as p:
            pipe = Pipe(p)
            try:
                require(pipe.read() == sha(WORKER), "Worker identity mismatch")
                pipe.send(base64.b64encode(blob))
                yield pipe
                p.stdin.close()
                # Docker can finish reclaiming a container after the last policy
                # response. That time belongs to the host, never to the entrant.
                if p.wait(timeout=25):
                    raise RuntimeError("Worker did not exit normally")
            except BrokenPipeError as e:
                if pipe.read() == "rejected":
                    raise Rejected("Rejected submission") from e
                raise RuntimeError("Worker transport failed") from e
            finally:
                if p.poll() is None:
                    p.kill()
                    if image:
                        try:
                            subprocess.run(
                                ["docker", "rm", "-f", name],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=12,
                                check=False,
                            )
                        except subprocess.TimeoutExpired:
                            # --rm remains active if the local Docker client is slow.
                            pass


def calculate(finals, peak):
    require(len(finals) > 0 and len(finals) % 2 == 0, "Incomplete pairs")
    count = len(finals)
    healthy = finals[::2]
    hits = sum(int(t["intervened"]) for t in healthy)
    return {
        "episodes": count,
        "accuracy": sum(t["correct"] for t in finals) * 100 / (count * 4167),
        "healthy_pct": hits * 100 / len(healthy),
        "eligible": 10 * hits <= len(healthy),
        "queries": sum(len(t["inspected"]) for t in finals) / count,
        "interventions": sum(len(t["interventions"]) for t in finals) / count,
        "stops": sum(int(t["early_stop"]) for t in finals),
        "refused": sum(t["refused"] for t in finals),
        "updates": sum(t["updates"] for t in finals) / count,
        "retained": sum(t["retained"] for t in finals) / count,
        "peak_fuel": peak,
    }


def evaluate(blob, episodes, image=None):
    env = Control.from_rows(episodes)
    finals = []
    peak = 0
    seen = {}
    with worker(blob, image) as pipe:
        for i, row in enumerate(episodes):
            require(
                (row["case"]["events"] == ["ok"] * 6) == (i % 2 == 0)
                and row["case"]["seed"] == episodes[i // 2 * 2]["case"]["seed"],
                "Unpaired cases",
            )
            x, _ = env.reset(options={"index": i})
            history = ()
            for n in range(8):
                history += (x.tobytes(),)
                pipe.send(json.dumps([n == 0, x.tolist()], allow_nan=False).encode())
                line = pipe.read()
                if line == "rejected":
                    raise Rejected("Rejected submission")
                a, fuel = json.loads(line)
                if (
                    type(a) is not int
                    or not 0 <= a < 8
                    or type(fuel) is not int
                    or not 0 <= fuel <= FUEL
                    or seen.setdefault(history, a) != a
                ):
                    raise Rejected("Invalid worker response")
                peak = max(peak, fuel)
                x, _, d, _, info = env.step(a)
                if d:
                    finals.append(info)
                    break
            else:
                raise Rejected("Call limit")
    env.close()
    return calculate(finals, peak)


def file_blob(path):
    with path.open("rb") as f:
        blob = f.read(LIMIT + 1)
    require(0 < len(blob) <= LIMIT, "Policy must be at most 192 KiB")
    return blob


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("agent", type=Path)
    p.add_argument("--container", action="store_true")
    a = p.parse_args()
    blob = file_blob(a.agent)
    print(
        json.dumps(
            {
                "agent": hashlib.sha256(blob).hexdigest(),
                "split": "dev",
                **evaluate(blob, rows("dev"), image_id() if a.container else None),
            },
            indent=2,
        )
    )
