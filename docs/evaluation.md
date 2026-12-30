# Evaluate a Diagnose 1.1 policy

Use Python 3.12 on Linux or macOS in a fresh virtual environment. Run these commands from the checkout.

```bash
python -m pip install -r requirements-replay.txt
python review_theta_v11.py
python -m thetabench.v11
python -m thetabench.v11.runner thetabench/v11/examples/fixed_forest.wasm
```

The reference module scores 42.335% validation accuracy on 12 development cases, with no interventions on healthy cases. Run `bash run_bench_v11.sh --offline` with Node.js available to check the full release, including all dashboard paths.

## Implement a policy

Export WebAssembly memory and `choose(stage: i32, width: i32) -> i32`. The judge writes 40 little-endian float32 values at address zero. See the [observation guide](https://github.com/InfronAI/ThetaGym/blob/main/docs/environment.md) and [sample](../thetabench/v11/examples/keep.wat). The actions in order from zero are keep, undo, inspect, lower learning rate, reset optimizer, clip, restore and stop. Module and memory limits are 192 KiB each. The host allows 500,000 fuel per episode and no imports. Use only trusted policies directly on your host.

To isolate a submitted module, start Docker and run the following commands.

```bash
python -m thetabench.v11.image
python -m thetabench.v11.runner thetabench/v11/examples/active_forest.wasm --container
```

The worker receives the visible observations. It has no host volume or network. Run a private round on a dedicated host with `python -m thetabench.v11.seasons pilot`, then `python -m thetabench.v11.service activate pilot`. The service supports local account enrollment, quotas, concurrent workers and revocation. See `python -m thetabench.v11.service --help`. The public site displays archived rounds only.

## Independent checks

The standalone reader checks all 32 public trees, recomputes the three primary comparisons and checks two rounds of receipts against the Wasm binaries. The packaged verifier also checks registered source hashes and policy inputs. The historical 1.0 manifest anchors the registration. This distribution includes the 1.0 and 1.1 control studies and the shared code they require. The runtime manifest covers the shipped implementation. Earlier experiments are outside this distribution.

## Full replication

Install `requirements-live.txt` and build the Docker worker. The training code fetches digest-pinned CIFAR-10 and CIFAR-100 files using curl. A full run trains new models, fits policies, scores a fresh private schedule and simulates two private rounds. It can require hours of compute.

```bash
DEVICE=cpu WORKERS=2 bash run_bench_v11.sh --reproduce results/replica
```

Use a new workspace or set `RESUME=1` for an interrupted run. Registration keys, schedules, checkpoints and account credentials must remain private. Only share the public subdirectory and the rendered HTML after review. Because the hidden schedule changes, compare aggregate effects across replications. Use the [earlier guide](evaluation-1.0.md) for the 36-value task.

## Cross-platform verification

Wasmtime 51 reported different initialization fuel for four reference modules on macOS and Linux. For example, the fixed forest used 187,562 units on the reference Mac and 23,721 on Linux ARM64. The archived file is covered by the runtime checksum. Replays must match every score, decision count and eligibility field exactly. Both recorded and observed fuel must fall within the 500,000-unit budget. Fuel is a runtime diagnostic and does not determine ranking.
