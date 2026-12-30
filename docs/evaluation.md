# Running an evaluation

Use a fresh Python 3.12 environment from the repository root. Replay works offline after installing the dependencies.

```bash
python -m pip install -r requirements-replay.txt
python review_theta.py
python -m thetabench.v10
python -m thetabench.v10.runner thetabench/v10/examples/fixed.wasm
```

The reference policy scores 49.012% validation accuracy and changes zero of six healthy runs. The runner uses all 12 development episodes. Test a new binary by replacing the last path. Only run trusted policies directly on your host.

## Implement a policy

Export WebAssembly memory and a function `choose(stage: i32, width: i32) -> i32`. There are no host imports. The judge writes 36 little-endian float32 values at address zero. The first argument is the zero-based stage. Inspect [the reference source](../thetabench/v10/examples/fixed.wat) for a complete example.

| Action | Effect |
| --- | --- |
| 0 | Keep the current update |
| 1 | Undo the last 16 updates |
| 2 | Spend an inspection and decide again at this stage |
| 3 | Halve the learning rate |
| 4 | Reset the optimizer |
| 5 | Enable gradient clipping |
| 6 | Restore the start of this 64-update stage |
| 7 | Stop training now |

A denied inspection advances the stage as keep. After two changes, the remaining updates run automatically. Stopping counts as an intervention on a healthy run. An episode has at most eight calls, 500,000 fuel units and 192 KiB of linear memory. See the [observation guide](https://github.com/InfronAI/ThetaGym/blob/main/docs/environment.md).

## What each check establishes

- `review_theta.py` independently reads trees, checks recorded observations and actions, and recomputes the main uncertainty interval. It also checks policy digests and round summaries.
- `python -m thetabench.v10` checks the registered source files, model inputs, seed statistics and update accounting. The historical v0.7 checksum list is the registration anchor. This distribution ships the control study and its dependencies. It omits earlier experiments. The runtime manifest covers the shared code included here.
- `python -m thetabench.v9.tools --index 1` starts a line-based public episode. Send one JSON object such as `{"tool":"inspect"}` or `{"tool":"keep"}` for each request.
- Public files cannot reconstruct private schedules, independently authenticate historical measurements or regenerate the exact sealed runs.

## Run an isolated evaluation

Install Docker, start its daemon and build the worker. The builder downloads the pinned Wasmtime wheel before assembling a narrow build context.

```bash
python -m thetabench.v10.image
python -m thetabench.v10.runner thetabench/v10/examples/fixed.wasm --container
```

The worker has no network, host mounts or credentials. The organizer runs the scheduler on the host. Use a dedicated machine for untrusted submissions.

## Reproduce the protocol with new private seeds

On Linux or macOS install `requirements-live.txt`. The training code uses curl to fetch the pinned [CIFAR-10 files](https://huggingface.co/datasets/uoft-cs/cifar10) and checks each digest. A formal replication trains 120 scenarios plus branches and takes substantial compute. Start in an empty directory under ignored `results/`. Keep registration keys, evaluation records, and snapshots private.

```bash
mkdir -p results/replica/public
cp thetabench/v8/data/{agents,calibration,train-*,dev-*}.json results/replica/public/
python -m thetabench.v8.judge run --device cpu --root results/replica/private --public results/replica/public
python -m thetabench.v8.judge audit --device cpu --root results/replica/private --public results/replica/public
```

The shell example uses Bash. A fresh registration changes the hidden schedule. The judge locks terminal models before using the 10,000 test images. Compare aggregate effects and intervention rates, allowing for device and schedule variation.

For a new submission season, run `python -m thetabench.v10.seasons pilot`, then `python -m thetabench.v10.service activate pilot` with the worker built. See `python -m thetabench.v10.service --help` for account enrollment and the loopback server. The public leaderboard displays archived references only.
