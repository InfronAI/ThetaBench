"""Loopback-only participant client. Never log a bearer token or follow redirects."""

import argparse
import http.client
import json
from pathlib import Path

from .runner import file_blob
from .seasons import PROTOCOL


def request(port, path, token=None, body=None, season=None, protocol=PROTOCOL):
    headers = {}
    if token:
        headers["Authorization"] = "Bearer " + token
    if body is not None:
        headers.update(
            {"Content-Type": "application/wasm", "Theta-Protocol": protocol, "Theta-Season": season}
        )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=80)
    try:
        conn.request("GET" if body is None else "POST", "/v1/" + path, body, headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("rules", "me", "leaderboard", "submit"))
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token", type=Path)
    p.add_argument("--season")
    p.add_argument("--agent", type=Path)
    a = p.parse_args()
    token = a.token.read_text().strip() if a.token else None
    if a.action == "submit":
        if not all((a.season, a.agent, token)):
            p.error("Supply --season, --agent and --token")
        status, result = request(a.port, "submissions", token, file_blob(a.agent), a.season)
    else:
        status, result = request(a.port, a.action, token)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(status != 200))
