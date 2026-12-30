# ThetaBench

**Can an agent catch a training failure before the loss changes?** ThetaBench tests whether an agent can rescue a struggling image classifier while leaving healthy runs alone.

![One model initialization produces a clean run and six disturbed runs. A policy controls training before the judge locks decisions and scores the models.](docs/principle.svg)

## The task

At six checkpoints the agent can keep training, undo updates, adjust the learning rate, reset the optimizer, clip gradients, restore a checkpoint or stop. It has **two inspections and two interventions** per run.

An inspection reveals changes in the weights and in the optimizer's memory of past gradients. Some faults alter that memory while predictions and weights still look normal. Paired runs show whether seeing inside the optimizer helps.

## How we verify it

We test four architectures across **24 initializations and seven matched scenarios**. Decisions are locked before the final models see the test set. A policy may change or stop at most 10% of healthy runs.

The registered forest policy gained **4.47 percentage points** over uninterrupted training, with a 95% interval of 3.21 to 5.83. It changed none of the 24 healthy runs. A forest with fixed inspection times scored even higher.

## Check the evidence

Run from a checkout with Python 3.12.

```bash
python -m pip install numpy
python review_theta_v11.py
```

The independent reader checks the public trees, recomputes paired comparisons and verifies two round summaries. The private schedules stay with the evaluator.

[Try a training run](https://infronai.github.io/ThetaBench/explore.html) · [Leaderboard](https://infronai.github.io/ThetaBench/) · [Run a policy](docs/evaluation.md) · [Harbor Hub](https://hub.harborframework.com/orgs/infronai/datasets/thetabench) · [Run the tasks](harbor/) · [Study](docs/study.md) · [ThetaGym](https://github.com/InfronAI/ThetaGym)
