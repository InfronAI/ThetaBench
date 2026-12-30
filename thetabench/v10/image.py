"""Build the isolated Linux judge from a narrow context with no user files."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .worker import RUNTIME

HERE = Path(__file__).resolve().parent
TAG = "thetabench-control-worker:1.0"


def build(wheels=None):
    with tempfile.TemporaryDirectory(prefix="theta-worker-build-") as d:
        p = Path(d)
        for k in ("Dockerfile", "worker.py"):
            shutil.copyfile(HERE / k, p / k)
        if wheels:
            choices = list(wheels.glob(f"wasmtime-{RUNTIME}-*manylinux*.whl"))
            if not choices:
                raise ValueError("Provide the Wasmtime Linux wheel")
            for f in choices:
                shutil.copyfile(f, p / f.name)
        else:
            arch = subprocess.check_output(
                ["docker", "version", "--format", "{{.Server.Arch}}"], text=True
            ).strip()
            suffix = {"arm64": "aarch64", "amd64": "x86_64"}[arch]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--only-binary=:all:",
                    "--no-deps",
                    "--platform",
                    "manylinux2014_" + suffix,
                    "--dest",
                    d,
                    "wasmtime==" + RUNTIME,
                ],
                check=True,
            )
        subprocess.run(
            ["docker", "build", "--network=none", "--pull=false", "-t", TAG, d], check=True
        )
    return image_id()


def image_id():
    value = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", TAG], text=True, timeout=15
    ).strip()
    if not value.startswith("sha256:") or len(value) != 71:
        raise ValueError("Missing worker image")
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheels", type=Path)
    print(build(p.parse_args().wheels))
