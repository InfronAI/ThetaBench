#!/bin/bash
set -eu
cd /app
python - <<'PYTHON'
import json
from pathlib import Path

data = json.loads(Path("train.json").read_text())
clean = [pair[0]["s" + "0"*i] for pair in data for i in range(6)]
limits = [max(floor, 1.25 * max(x[i] for x in clean)) for i, floor in enumerate([0.055, 0.60, 0.45, 0.025])]
# Give early and late disturbances equal inspection coverage.
config = dict(inspect=[2, 5], loss=limits[0], body=limits[1], head=limits[2], pressure=limits[3])
Path("answer.json").write_text(json.dumps(config))
PYTHON
