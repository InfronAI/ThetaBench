# ThetaBench for Harbor

**Can an agent fix a training failure without disrupting a healthy run?** These three offline tasks use records from real CIFAR-10 training runs. A fault can affect the optimizer before it changes the loss. By comparing runs from the same starting weights, you can see whether an intervention helped.

[![The same policy handles healthy and disturbed runs. The study measures test accuracy and counts unnecessary interventions after all decisions are locked.](https://cdn.jsdelivr.net/gh/InfronAI/ThetaBench@v1.1.0/docs/principle.svg)](../docs/principle.svg)

## The tasks

| Task | What to do | What passes |
| --- | --- | --- |
| [Control](./thetabench-control/instruction.md) | Use 20 examples to decide when to inspect the model and undo harmful updates. | Average at least 36.5% validation accuracy on 12 development runs. Leave all six healthy runs alone. |
| [Audit](./thetabench-audit/instruction.md) | Reconstruct inspections, rollbacks and early stops from action logs. | Match all 32 records. |
| [Compare](./thetabench-paired/instruction.md) | Compare a policy with two baselines on the same 24 models. | Reproduce the mean gains, win counts and confidence intervals. |

## Run and verify

Install Harbor and start Docker. Run the three tasks from [Harbor Hub](https://hub.harborframework.com/orgs/infronai/datasets/thetabench) or use the GitHub registry.

```bash
harbor run -d infronai/thetabench@1.1.0 -a oracle
harbor run --repo InfronAI/ThetaBench -d thetabench@1.1.0 -a oracle
```

You can also download [the same three task directories from Hugging Face](https://huggingface.co/datasets/InfronAI/ThetaBench/tree/v1.1.0). From the dataset root or this directory, run `harbor run -p . -a oracle`.

Each agent writes a JSON answer. A separate verifier scores it as 0 or 1. The reference solutions should score 1 on every task. Change `-a oracle` to `-a nop` to check that empty submissions score 0.

The solutions are public. These tasks test the agent's work on training records. See the [formal study](../docs/study.md) for the classifier accuracy results.
