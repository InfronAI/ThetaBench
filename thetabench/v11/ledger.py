"""WAL-enabled SQLite transactional ledger for concurrent multi-account season evaluation."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Any, Iterator

from ..protocol import identity, require, sha
from .runner import TIMEOUT, WORKER
from .seasons import directory, load_season, seal
from .spec import PROTOCOL
from .worker import FUEL, LIMIT

SCHEMA: str = """
CREATE TABLE IF NOT EXISTS accounts (
  uid TEXT PRIMARY KEY,
  token TEXT NOT NULL UNIQUE,
  expires INTEGER NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS seasons (
  name TEXT PRIMARY KEY,
  seal TEXT UNIQUE NOT NULL,
  expires INTEGER NOT NULL,
  quota INTEGER NOT NULL,
  worker TEXT NOT NULL,
  image TEXT NOT NULL,
  active INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
  season TEXT NOT NULL,
  uid TEXT NOT NULL,
  digest TEXT NOT NULL,
  state TEXT NOT NULL,
  started INTEGER NOT NULL,
  receipt TEXT,
  PRIMARY KEY (season, uid, digest)
);
CREATE UNIQUE INDEX IF NOT EXISTS current_round ON seasons (active) WHERE active = 1;
"""


class ClientError(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status: int = status


def credential(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@contextmanager
def transaction(root: Path) -> Iterator[sqlite3.Connection]:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(root / "organizer.sqlite3", timeout=15.0)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=15000")
        db.executescript(SCHEMA)
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def enroll(root: Path, uid: str, token_file: Path, days: int = 30) -> None:
    require(
        bool(re.fullmatch(r"[a-z][a-z0-9_-]{1,31}", uid)) and 0 < days <= 366,
        "Invalid account identifier or expiration window",
    )
    token = secrets.token_urlsafe(32)
    with transaction(root) as db:
        db.execute(
            "INSERT INTO accounts(uid, token, expires) VALUES(?, ?, ?)",
            (uid, credential(token), int(time.time()) + 86400 * days),
        )
        fd = os.open(token_file, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
            f.flush()
            os.fsync(f.fileno())


def revoke(root: Path, uid: str) -> None:
    with transaction(root) as db:
        require(
            db.execute("UPDATE accounts SET revoked=1 WHERE uid=?", (uid,)).rowcount == 1,
            "Account not found",
        )


def activate(root: Path, name: str, image: str, days: int = 7, quota: int = 5) -> None:
    require(
        1 <= days <= 90 and 1 <= quota <= 100 and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", image)),
        "Invalid season activation settings",
    )
    batch = load_season(root, name)
    ids = {r["case"]["seed"] for r in batch}  # type: ignore[index]
    require(len(ids) * 2 == len(batch), "Season batch must consist of matched pairs")
    cohort_seal = seal(directory(root, name))
    with transaction(root) as db:
        for prev in db.execute("SELECT name FROM seasons"):
            grid_doc = json.loads((directory(root, prev["name"]) / "grid.json").read_text())
            require(
                ids.isdisjoint(c["seed"] for c in grid_doc["cases"]),
                "Private season seeds overlapped with a previous round",
            )
        db.execute("UPDATE seasons SET active=0 WHERE active=1")
        db.execute(
            "INSERT INTO seasons VALUES(?, ?, ?, ?, ?, ?, 1)",
            (name, cohort_seal, int(time.time()) + 86400 * days, quota, sha(WORKER), image),
        )


def active(db: sqlite3.Connection) -> dict[str, Any]:
    item = db.execute("SELECT * FROM seasons WHERE active=1").fetchone()
    if not item or item["expires"] <= time.time():
        raise ClientError(410, "season closed")
    return dict(item)


def user(db: sqlite3.Connection, token: str) -> str:
    row = db.execute(
        "SELECT uid FROM accounts WHERE token=? AND expires>? AND revoked=0",
        (credential(token), time.time()),
    ).fetchone()
    if not row:
        raise ClientError(401, "invalid credential")
    return str(row["uid"])


def expire(db: sqlite3.Connection) -> None:
    db.execute(
        "UPDATE entries SET state='failed' WHERE state='running' AND started<?",
        (time.time() - TIMEOUT - 60,),
    )


def used(db: sqlite3.Connection, season: str, uid: str) -> int:
    return int(
        db.execute(
            "SELECT count(*) FROM entries WHERE season=? AND uid=? AND state!='failed'",
            (season, uid),
        ).fetchone()[0]
    )


def info(root: Path, token: str | None = None) -> dict[str, Any]:
    with transaction(root) as db:
        cfg = active(db)
        out: dict[str, Any] = {
            "protocol": PROTOCOL,
            "season": cfg["name"],
            "commitment": cfg["seal"],
            "expires_utc": cfg["expires"],
            "quota": cfg["quota"],
            "worker": cfg["worker"],
            "max_bytes": LIMIT,
            "fuel_per_episode": FUEL,
            "timeout_seconds": TIMEOUT,
            "healthy_limit_pct": 10,
            "ranking": "eligible best accuracy per account",
        }
        if token is not None:
            uid = user(db, token)
            expire(db)
            out.update(uid=uid, remaining=cfg["quota"] - used(db, cfg["name"], uid))
        return out


def checked(raw_json: str) -> dict[str, Any]:
    item = json.loads(raw_json)
    require(item["id"] == identity(item["result"]), "Tampered receipt detected")
    return item


def reserve(
    root: Path, token: str, season: str | None, digest: str
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    with transaction(root) as db:
        uid = user(db, token)
        cfg = active(db)
        if season != cfg["name"]:
            raise ClientError(409, "wrong season")
        expire(db)
        args = (season, uid, digest)
        old = db.execute(
            "SELECT * FROM entries WHERE season=? AND uid=? AND digest=?", args
        ).fetchone()
        if old:
            if old["state"] == "done":
                return cfg, uid, checked(old["receipt"])
            if old["state"] == "running":
                raise ClientError(409, "in progress")
            if old["state"] == "rejected":
                raise ClientError(422, "module rejected")
        if used(db, season, uid) >= cfg["quota"]:
            raise ClientError(429, "season quota exhausted")
        db.execute(
            "INSERT OR REPLACE INTO entries VALUES(?, ?, ?, 'running', ?, NULL)",
            (*args, int(time.time())),
        )
        return cfg, uid, None


def finish(
    root: Path,
    cfg: dict[str, Any],
    uid: str,
    digest: str,
    state: str,
    result: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    require(
        state in ("done", "failed", "rejected") and (state == "done") == (result is not None),
        "Invalid terminal ledger transition",
    )
    receipt: dict[str, Any] | None = None
    if state == "done" and result is not None:
        data = {
            "protocol": PROTOCOL,
            "account": uid,
            "season": cfg["name"],
            "commitment": cfg["seal"],
            "policy": digest,
            "worker": cfg["worker"],
            "metrics": result,
        }
        receipt = {"result": data, "id": identity(data)}
    with transaction(root) as db:
        cur = db.execute(
            "UPDATE entries SET state=?, receipt=? WHERE season=? AND uid=? AND digest=? AND state='running'",
            (state, json.dumps(receipt, allow_nan=False), cfg["name"], uid, digest),
        )
        require(cur.rowcount == 1, "Lost running reservation slot")
    return receipt


def leaderboard(root: Path) -> dict[str, Any]:
    with transaction(root) as db:
        cfg = active(db)
        rows = db.execute(
            "SELECT uid, digest, receipt FROM entries JOIN accounts USING(uid) "
            "WHERE state='done' AND season=? AND revoked=0",
            (cfg["name"],),
        )
        best: dict[str, tuple[tuple[float, str], dict[str, Any]]] = {}
        for row in rows:
            item = checked(row["receipt"])
            val = item["result"]
            uid = str(row["uid"])
            require(
                val["season"] == cfg["name"]
                and val["account"] == uid
                and val["policy"] == row["digest"]
                and val["commitment"] == cfg["seal"],
                "Unbound receipt in leaderboard",
            )
            m = val["metrics"]
            sort_key = (-float(m["accuracy"]), str(val["policy"]))
            if m["eligible"] and (uid not in best or sort_key < best[uid][0]):
                best[uid] = (
                    sort_key,
                    {
                        "account": uid,
                        "accuracy": m["accuracy"],
                        "healthy_pct": m["healthy_pct"],
                        "receipt": item["id"],
                    },
                )
        return {
            "protocol": PROTOCOL,
            "season": cfg["name"],
            "entries": [
                v for _, v in sorted(best.values(), key=lambda pair: (pair[0], pair[1]["account"]))
            ],
        }
