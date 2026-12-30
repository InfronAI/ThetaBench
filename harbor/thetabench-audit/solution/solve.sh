#!/bin/bash
set -eu
cd /app
python - <<'PYTHON'
from pathlib import Path
import json

def audit(actions):
    paid = denied = changes = stage = lost = 0
    seen = False
    executed = 5120
    for a in actions:
        if stage == 6 or changes == 2:
            break
        if a == 2 and not seen and paid < 2:
            paid += 1
            seen = True
            continue
        denied += a == 2
        stage += 1
        seen = False
        if a == 7:
            executed = 4704 + 64 * stage
            break
        changes += a in (1,3,4,5,6)
        lost += {1:16,6:64}.get(a,0)
    return [paid, denied, executed, executed-lost, 5120-executed]

rows = json.loads(Path("actions.json").read_bytes())
Path("answer.json").write_text(json.dumps({k:audit(v) for k,v in rows.items()}))
PYTHON
