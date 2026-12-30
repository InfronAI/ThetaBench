import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHS = ("cnn", "mlp", "res")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()
