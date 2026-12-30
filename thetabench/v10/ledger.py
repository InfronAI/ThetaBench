"""Organizer state. Serialize quota reservations and cache one receipt per module and account."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager

from ..protocol import identity, require, sha
from .runner import TIMEOUT, WORKER
from .seasons import PROTOCOL, directory, load_season, seal
from .worker import FUEL, LIMIT

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
  uid TEXT PRIMARY KEY, token TEXT NOT NULL UNIQUE, expires INTEGER NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS seasons (
  name TEXT PRIMARY KEY, seal TEXT UNIQUE NOT NULL, expires INTEGER NOT NULL, quota INTEGER NOT NULL,
  worker TEXT NOT NULL, image TEXT NOT NULL, active INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS entries (
  season TEXT NOT NULL, uid TEXT NOT NULL, digest TEXT NOT NULL, state TEXT NOT NULL, started INTEGER NOT NULL, receipt TEXT,
  PRIMARY KEY (season, uid, digest));
CREATE UNIQUE INDEX IF NOT EXISTS current_round ON seasons (active) WHERE active = 1;
"""


class ClientError(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


def credential(value):
    return hashlib.sha256(value.encode()).hexdigest()


@contextmanager
def transaction(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(root / "organizer.sqlite3", timeout=8)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


def enroll(root, uid, token_file, days=30):
    require(
        re.fullmatch("[a-z][a-z0-9_-]{1,31}", uid) and 0 < days <= 366, "Invalid user or validity"
    )
    token = secrets.token_urlsafe(32)
    with transaction(root) as db:
        db.execute(
            "INSERT INTO accounts(uid,token,expires) VALUES(?,?,?)",
            (uid, credential(token), int(time.time()) + 86400 * days),
        )
        fd = os.open(token_file, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
            f.flush()
            os.fsync(f.fileno())


def revoke(root, uid):
    with transaction(root) as db:
        require(
            db.execute("UPDATE accounts SET revoked=1 WHERE uid=?", (uid,)).rowcount == 1,
            "Unknown account",
        )


def activate(root, name, image, days=7, quota=3):
    require(
        1 <= days <= 90 and 1 <= quota <= 100 and re.fullmatch(r"sha256:[0-9a-f]{64}", image),
        "Invalid season settings",
    )
    batch = load_season(root, name)
    ids = {r["case"]["seed"] for r in batch}
    require(len(ids) * 2 == len(batch), "Unpaired season")
    cohort = seal(directory(root, name))
    with transaction(root) as db:
        for prev in db.execute("SELECT name FROM seasons"):
            grid = json.loads((directory(root, prev["name"]) / "grid.json").read_text())
            require(ids.isdisjoint(c["seed"] for c in grid["cases"]), "Reused private seed")
        db.execute("UPDATE seasons SET active=0 WHERE active=1")
        db.execute(
            "INSERT INTO seasons VALUES(?,?,?,?,?,?,1)",
            (name, cohort, int(time.time()) + 86400 * days, quota, sha(WORKER), image),
        )


def active(db):
    item = db.execute("SELECT * FROM seasons WHERE active=1").fetchone()
    if not item or item["expires"] <= time.time():
        raise ClientError(410, "season closed")
    return dict(item)


def user(db, token):
    r = db.execute(
        "SELECT uid FROM accounts WHERE token=? AND expires>? AND revoked=0",
        (credential(token), time.time()),
    ).fetchone()
    if not r:
        raise ClientError(401, "invalid credential")
    return r["uid"]


def expire(db):
    db.execute(
        "UPDATE entries SET state='failed' WHERE state='running' AND started<?",
        (time.time() - TIMEOUT - 60,),
    )


def used(db, season, uid):
    return db.execute(
        "SELECT count(*) FROM entries WHERE season=? AND uid=? AND state!='failed'", (season, uid)
    ).fetchone()[0]


def info(root, token=None):
    with transaction(root) as db:
        cfg = active(db)
        out = {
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


def checked(value):
    item = json.loads(value)
    require(item["id"] == identity(item["result"]), "Invalid receipt")
    return item


def reserve(root, token, season, digest):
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
            "INSERT OR REPLACE INTO entries VALUES(?,?,?,'running',?,NULL)",
            (*args, int(time.time())),
        )
        return cfg, uid, None


def finish(root, cfg, uid, digest, state, result=None):
    require(
        state in ("done", "failed", "rejected") and (state == "done") == bool(result),
        "Unknown state",
    )
    receipt = None
    if state == "done":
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
        cursor = db.execute(
            "UPDATE entries SET state=?,receipt=? WHERE season=? AND uid=? AND digest=? AND state='running'",
            (state, json.dumps(receipt, allow_nan=False), cfg["name"], uid, digest),
        )
        require(cursor.rowcount == 1, "Lost reservation")
    return receipt


def leaderboard(root):
    with transaction(root) as db:
        cfg = active(db)
        rows = db.execute(
            "SELECT uid,digest,receipt FROM entries JOIN accounts USING(uid) WHERE state='done' AND season=? AND revoked=0",
            (cfg["name"],),
        )
        best = {}
        for row in rows:
            item = checked(row["receipt"])
            value = item["result"]
            uid = row["uid"]
            require(
                value["season"] == cfg["name"]
                and value["account"] == uid
                and value["policy"] == row["digest"]
                and value["commitment"] == cfg["seal"],
                "Unbound receipt",
            )
            m = value["metrics"]
            key = (-m["accuracy"], value["policy"])
            if m["eligible"] and (uid not in best or key < best[uid][0]):
                best[uid] = (
                    key,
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
