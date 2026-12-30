"""Build or reuse the isolated Linux judge container image for ThetaBench 1.1."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .worker import RUNTIME

HERE: Path = Path(__file__).resolve().parent
TAG: str = "thetabench-diagnose-worker:1.1"
BASE_V10_TAG: str = "thetabench-control-worker:1.0"


def _has_image(tag: str) -> bool:
    res = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return res.returncode == 0 and res.stdout.strip().startswith("sha256:")


def build(wheels: Path | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="theta-v11-build-") as d:
        p = Path(d)
        shutil.copyfile(HERE / "worker.py", p / "worker.py")
        if wheels is None and _has_image(BASE_V10_TAG):
            # 100% offline deterministic build reusing the sealed wasmtime==51.0.0 runtime layer.
            (p / "Dockerfile").write_text(
                f"FROM {BASE_V10_TAG}\n"
                "USER 0:0\n"
                "COPY worker.py /opt/diagnose/worker.py\n"
                "USER 65534:65534\n"
                'ENTRYPOINT ["python", "-I", "-B", "-u", "/opt/diagnose/worker.py"]\n'
            )
            subprocess.run(
                ["docker", "build", "--network=none", "--pull=false", "-t", TAG, str(p)],
                check=True,
            )
            return image_id()

        shutil.copyfile(HERE / "Dockerfile", p / "Dockerfile")
        if wheels is not None:
            choices = list(wheels.glob(f"wasmtime-{RUNTIME}-*manylinux*.whl"))
            if not choices:
                raise ValueError("Provide a matching Wasmtime Linux wheel")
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
                    str(p),
                    "wasmtime==" + RUNTIME,
                ],
                check=True,
            )
        subprocess.run(
            ["docker", "build", "--network=none", "--pull=false", "-t", TAG, str(p)],
            check=True,
        )
    return image_id()


def image_id() -> str:
    value = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", TAG], text=True, timeout=15
    ).strip()
    if not value.startswith("sha256:") or len(value) != 71:
        raise ValueError("Missing v1.1 worker container image")
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheels", type=Path)
    print(build(p.parse_args().wheels))
