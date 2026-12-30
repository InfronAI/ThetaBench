# ThetaBench

**Can an agent rescue a failing training run and leave a healthy one alone?**

ThetaBench tests that question on image classifiers. The agent sees training signals at six checkpoints. It can spend two inspections to see how the weights moved and make up to two changes, such as undoing a bad update or lowering the learning rate. It can also stop early.

![A shared model follows healthy and disturbed paths. The same policy controls both before the judge checks accuracy and unnecessary interventions.](docs/principle.svg)

## What makes this useful?

A sudden change in weights can leave the model's current predictions unchanged. A controller that only watches loss may miss it. Matched runs let you measure when weight information helps and how often the controller interferes with normal training.

## How we verify it

The formal study pairs five scenarios for each of 24 model initializations across four architectures. We lock every decision before scoring the final models on test images. A policy must intervene on at most 10% of healthy runs. Inspections alone do not count.

Gated PPO gained **2.79 percentage points** over always continuing, with a 95% interval of **1.84 to 3.83**. A simple rollback rule performed about as well.

## Check the evidence

Run these commands from a checkout with Python 3.12.

```bash
python -m pip install numpy
python review_theta.py
```

The independent reader checks public trajectories, recomputes the paired result and verifies two round summaries. Private test runs stay with the evaluator.

[Leaderboard](https://infronai.github.io/ThetaBench/) · [Run a policy](docs/evaluation.md) · [Harbor tasks](harbor/) · [Study report](docs/study.md) · [Train with ThetaGym](https://github.com/InfronAI/ThetaGym)
