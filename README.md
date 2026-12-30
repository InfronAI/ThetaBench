# ThetaBench

**Can an agent catch a training failure before the loss changes?** ThetaBench tests whether an agent can rescue an image classifier while leaving healthy training runs alone.

[Try a run](https://infronai.github.io/ThetaBench/explore.html) · [See the scores](https://infronai.github.io/ThetaBench/) · [Hugging Face dataset](https://huggingface.co/datasets/InfronAI/ThetaBench)

[![Each model starts one healthy run and six disturbed runs. The same policy acts on all seven before the evaluator scores accuracy and counts interventions on healthy runs.](https://cdn.jsdelivr.net/gh/InfronAI/ThetaBench@v1.1.0/docs/principle.svg)](docs/principle.svg)

## What the agent does

At six checkpoints, the agent decides whether to continue, undo recent updates, adjust training or stop. It can **inspect twice and intervene twice** per run.

## Why look inside the model?

A fault can corrupt the optimizer’s memory of past gradients while weights and predictions still look normal. Inspecting both the weights and that memory can reveal the fault before the next update.

## How we score a policy

We test 24 models across four architectures. Each model starts seven CIFAR-10 runs from the same weights. One stays healthy and six face different faults. We lock every decision before measuring test accuracy. A policy may change or stop at most 10% of healthy runs.

The [registered policy](docs/study.md) improved test accuracy by **4.47 percentage points** over uninterrupted training. It left all 24 healthy runs alone.

## Verify the result

Run these commands from the repository root with Python 3.12.

```bash
python -m pip install numpy
python review_theta_v11.py
```

The script checks 32 public training trees and recomputes the paired comparisons. Look for a gain of `4.469` points against `keep` and `"passes": true`.

[Evaluate your policy](docs/evaluation.md) · [Train one in ThetaGym](https://github.com/InfronAI/ThetaGym) · [Run the Harbor tasks](harbor/) · [Harbor Hub](https://hub.harborframework.com/orgs/infronai/datasets/thetabench)
