# ThetaBench for Harbor

Three offline terminal tasks ask an agent to design a decision rule, reconstruct a controller's history and analyze an experiment. Each task accepts a small JSON file. A separate verifier scores it without running submitted code.

Run the three tasks from [Harbor Hub](https://hub.harborframework.com/orgs/infronai/datasets/thetabench) with Harbor and Docker.

    harbor run -d infronai/thetabench@1.1.0 -a oracle

You can also use the GitHub registry. The registry pins the task files to a specific commit.

    harbor run --repo InfronAI/ThetaBench -d thetabench@1.1.0 -a oracle

From a checkout, you can also select the registry with `harbor run --registry-path registry.json -d thetabench@1.1.0 -a oracle` in the repository root.

The control task replays 12 public development episodes. The other tasks use public training traces and released model-level aggregates. The three binary rewards measure task completion. Keep them separate from the [formal CIFAR-10 scores](https://github.com/InfronAI/ThetaBench).

Run a local copy with `harbor run -p ./thetabench-control -a oracle` from this directory. Use `-a nop` to check that an empty submission fails.

MIT license. See the [source repository](https://github.com/InfronAI/ThetaBench).
