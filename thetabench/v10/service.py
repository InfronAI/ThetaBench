"""Loopback competition API with operator-issued pseudonyms, opaque tokens and sealed seasons."""

import argparse
import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ..protocol import require, sha
from . import ledger
from .image import image_id
from .runner import LIMIT, WORKER, Rejected, evaluate
from .seasons import HOME, PROTOCOL, directory, load_season, seal


def submit(root, token, season, blob):
    if not 0 < len(blob) <= LIMIT:
        raise ledger.ClientError(413, "invalid size")
    digest = hashlib.sha256(blob).hexdigest()
    cfg, uid, prior = ledger.reserve(root, token, season, digest)
    if prior:
        return prior
    try:
        require(sha(WORKER) == cfg["worker"] and cfg["image"] == image_id(), "Worker changed")
        cohort = load_season(root, cfg["name"])
        require(seal(directory(root, cfg["name"])) == cfg["seal"], "Changed cohort")
        metrics = evaluate(blob, cohort, cfg["image"])
    except Rejected as e:
        ledger.finish(root, cfg, uid, digest, "rejected")
        raise ledger.ClientError(422, "module rejected") from e
    except Exception:
        ledger.finish(root, cfg, uid, digest, "failed")
        raise
    return ledger.finish(root, cfg, uid, digest, "done", metrics)


class API(BaseHTTPRequestHandler):
    server_version = "ThetaBench"
    sys_version = ""

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def bearer(self):
        raw = self.headers.get("Authorization", "")
        if not raw.startswith("Bearer ") or len(raw) > 256:
            raise ledger.ClientError(401, "credential required")
        return raw[7:]

    def route(self):
        root = self.server.root
        if self.command == "GET":
            if self.path == "/v1/rules":
                return ledger.info(root)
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
            return submit(root, token, self.headers.get("Theta-Season"), data)
        raise ledger.ClientError(404, "route not found")

    def reply(self):
        self.close_connection = True
        try:
            result = self.route()
            status = 200
        except ledger.ClientError as e:
            result = {"error": str(e)}
            status = e.status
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


def server(root, port=0):
    srv = HTTPServer(("127.0.0.1", port), API)
    srv.root = root
    return srv


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HOME)
    subs = p.add_subparsers(dest="op", required=True)
    add = subs.add_parser("enroll")
    add.add_argument("account")
    add.add_argument("token_file", type=Path)
    add.add_argument("--days", type=int, default=30)
    subs.add_parser("revoke").add_argument("account")
    rotate = subs.add_parser("activate")
    rotate.add_argument("name")
    rotate.add_argument("--quota", type=int, default=3)
    rotate.add_argument("--days", type=int, default=7)
    subs.add_parser("show")
    subs.add_parser("serve").add_argument("--port", type=int, default=8765)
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
        with server(a.root, a.port) as srv:
            print(f"Listening on http://127.0.0.1:{srv.server_port}/v1/rules", flush=True)
            srv.serve_forever()


if __name__ == "__main__":
    main()
