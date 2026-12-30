#!/bin/bash
set -eu
cd /app
python - <<'PYTHON'
import json, random, statistics
from pathlib import Path
rows = json.loads(Path("results.json").read_text())
by = {(r["model"],r["policy"]):r["accuracy"] for r in rows}
ids=sorted({r["model"] for r in rows})
out={}
for base in ("keep","weight_undo"):
    rng=random.Random(401)
    d=[by[i,"active_forest"]-by[i,base] for i in ids]
    b=[sum(d[rng.randrange(24)] for _ in ids)/24 for _ in range(20000)]
    q=statistics.quantiles(b,n=40,method="inclusive")
    out[base]=[sum(d)/24,sum(x>1e-10 for x in d),q[0],q[-1]]
Path("answer.json").write_text(json.dumps(out))
PYTHON
