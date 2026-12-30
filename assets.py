import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("THETA_DATA", ROOT / "data")).resolve()
SOURCES = json.loads((ROOT / "thetabench/sources.json").read_text())


def verify(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise OSError(f"Incomplete file: {path}")
    if spec["sha256"]:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != spec["sha256"]:
            raise OSError(f"SHA256 mismatch: {path}")
    else:
        json.loads(path.read_text())


def fetch(key, name, check=False):
    source = SOURCES[key]
    spec = source["files"][name]
    path = DATA / key / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and path.stat().st_size == spec["bytes"]:
            verify(path, spec)
            return path
        url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}"
        tmp = path.with_name(name.split("/")[-1] + ".part")
        print(f"↓ {key}/{name}  {spec['bytes'] / 1e6:.1f} MB", flush=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1000",
                "--speed-time",
                "60",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        try:
            verify(tmp, spec)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(path)
    return path
