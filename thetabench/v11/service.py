"""Concurrent ThreadingHTTPServer judge service with bounded container evaluation."""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from typing import Any

from ..protocol import require, sha
from . import ledger
from .image import image_id
from .runner import LIMIT, TIMEOUT, WORKER, Rejected, evaluate
from .seasons import HOME, directory, load_season, seal
from .spec import PROTOCOL

DEFAULT_CONCURRENCY: int = 2


class ConcurrentJudgeServer(ThreadingHTTPServer):
    daemon_threads: bool = True

    def __init__(
        self,
        addr: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        root: Path,
        max_workers: int = DEFAULT_CONCURRENCY,
    ) -> None:
        require(1 <= max_workers <= 16, "Invalid max_workers concurrency bound")
        super().__init__(addr, handler)
        self.root: Path = root
        self.max_workers: int = max_workers
        self.slots: threading.BoundedSemaphore = threading.BoundedSemaphore(max_workers)


def submit(
    root: Path,
    token: str,
    season: str | None,
    blob: bytes,
    slots: threading.BoundedSemaphore | None = None,
) -> dict[str, Any]:
    if not 0 < len(blob) <= LIMIT:
        raise ledger.ClientError(413, "invalid size")
    digest = hashlib.sha256(blob).hexdigest()
    cfg, uid, prior = ledger.reserve(root, token, season, digest)
    if prior is not None:
        return prior
    acquired = True
    if slots is not None:
        acquired = slots.acquire(timeout=TIMEOUT + 15)
        if not acquired:
            ledger.finish(root, cfg, uid, digest, "failed")
            raise ledger.ClientError(503, "worker pool saturated")
    try:
        require(sha(WORKER) == cfg["worker"] and cfg["image"] == image_id(), "Worker image changed")
        cohort = load_season(root, cfg["name"])
        require(seal(directory(root, cfg["name"])) == cfg["seal"], "Season cohort modified")
        metrics = evaluate(blob, cohort, cfg["image"])  # type: ignore[arg-type]
    except Rejected as exc:
        ledger.finish(root, cfg, uid, digest, "rejected")
        raise ledger.ClientError(422, "module rejected") from exc
    except Exception:
        ledger.finish(root, cfg, uid, digest, "failed")
        raise
    finally:
        if slots is not None and acquired:
            slots.release()
    res = ledger.finish(root, cfg, uid, digest, "done", metrics)
    assert res is not None
    return res


class JudgeAPI(BaseHTTPRequestHandler):
    server_version: str = "ThetaBench/1.1"
    sys_version: str = ""

    def log_message(self, *args: Any) -> None:
        pass

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(15)

    def bearer(self) -> str:
        raw = self.headers.get("Authorization", "")
        if not raw.startswith("Bearer ") or len(raw) > 256:
            raise ledger.ClientError(401, "credential required")
        return raw[7:]

    def route(self) -> dict[str, Any]:
        srv: ConcurrentJudgeServer = self.server  # type: ignore[assignment]
        root = srv.root
        if self.command == "GET":
            if self.path == "/v1/rules":
                out = ledger.info(root)
                out["max_workers"] = srv.max_workers
                return out
            if self.path == "/v1/me":
                return ledger.info(root, self.bearer())
            if self.path == "/v1/leaderboard":
                return ledger.leaderboard(root)
        if self.command == "POST" and self.path == "/v1/submissions":
            token = self.bearer()
            if self.headers.get("Theta-Protocol") != PROTOCOL:
                raise ledger.ClientError(409, "wrong protocol")
            if self.headers.get("Content-Type") != "application/wasm":
                raise ledger.ClientError(415, "application/wasm required")
            n = self.headers.get("Content-Length", "")
            if (
                self.headers.get_all("Transfer-Encoding")
                or self.headers.get_all("Content-Length") != [n]
                or not n.isascii()
                or not n.isdecimal()
                or len(n) > 6
                or not 0 < int(n) <= LIMIT
            ):
                raise ledger.ClientError(413, "invalid body size")
            ledger.info(root, token)
            data = self.rfile.read(int(n))
            if len(data) != int(n):
                raise ledger.ClientError(400, "truncated body")
            return submit(root, token, self.headers.get("Theta-Season"), data, srv.slots)
        raise ledger.ClientError(404, "route not found")

    def reply(self) -> None:
        self.close_connection = True
        try:
            result = self.route()
            status = 200
        except ledger.ClientError as exc:
            result = {"error": str(exc)}
            status = exc.status
        except Exception:
            result = {"error": "service unavailable"}
            status = 503
        body = json.dumps(result, ensure_ascii=True, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = reply


def server(root: Path, port: int = 0, max_workers: int = DEFAULT_CONCURRENCY) -> ConcurrentJudgeServer:
    return ConcurrentJudgeServer(("127.0.0.1", port), JudgeAPI, root, max_workers=max_workers)


def main() -> None:
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HOME)
    subs = p.add_subparsers(dest="op", required=True)

    add = subs.add_parser("enroll")
    add.add_argument("account")
    add.add_argument("token_file", type=Path)
    add.add_argument("--days", type=int, default=30)

    subs.add_parser("revoke").add_argument("account")

    rot = subs.add_parser("activate")
    rot.add_argument("name")
    rot.add_argument("--quota", type=int, default=5)
    rot.add_argument("--days", type=int, default=7)

    subs.add_parser("show")

    srv_p = subs.add_parser("serve")
    srv_p.add_argument("--port", type=int, default=8766)
    srv_p.add_argument("--workers", type=int, default=DEFAULT_CONCURRENCY)

    a = p.parse_args()
    if a.op == "enroll":
        ledger.enroll(a.root, a.account, a.token_file, a.days)
    elif a.op == "revoke":
        ledger.revoke(a.root, a.account)
    elif a.op == "activate":
        ledger.activate(a.root, a.name, image_id(), a.days, a.quota)
        print(json.dumps(ledger.info(a.root)))
    elif a.op == "show":
        print(json.dumps(ledger.leaderboard(a.root)))
    else:
        with server(a.root, a.port, max_workers=a.workers) as srv:
            print(
                f"Listening concurrently ({a.workers} workers) on http://127.0.0.1:{srv.server_port}/v1/rules",
                flush=True,
            )
            srv.serve_forever()


if __name__ == "__main__":
    main()
