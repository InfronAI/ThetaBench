"""Loopback-only HTTP client for ThetaBench 1.1 concurrent judge service."""

from __future__ import annotations

import argparse
import http.client
import json
from pathlib import Path
from typing import Any

from .runner import file_blob
from .spec import PROTOCOL


def request(
    port: int,
    path: str,
    token: str | None = None,
    body: bytes | None = None,
    season: str | None = None,
    protocol: str = PROTOCOL,
) -> tuple[int, dict[str, Any]]:
    headers: dict[str, str] = {}
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    if body is not None:
        headers["Content-Type"] = "application/wasm"
        headers["Theta-Protocol"] = protocol
        if season is not None:
            headers["Theta-Season"] = season
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        conn.request("GET" if body is None else "POST", "/v1/" + path, body, headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("rules", "me", "leaderboard", "submit"))
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--token", type=Path)
    p.add_argument("--season")
    p.add_argument("--agent", type=Path)
    a = p.parse_args()
    tok = a.token.read_text().strip() if a.token is not None else None
    if a.action == "submit":
        if not (a.season and a.agent and tok):
            p.error("Supply --season, --agent and --token")
        status, result = request(a.port, "submissions", tok, file_blob(a.agent), a.season)
    else:
        status, result = request(a.port, a.action, tok)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(status != 200))
