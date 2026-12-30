# A Weight-Space-Aware Benchmark for Autonomous Neural Network Training

Technical report · ThetaBench 1.0 · Public research release

## Research question

If an agent can intervene during training, can it improve final test accuracy without disturbing healthy runs? A classifier can change internally while its current predictions barely move. For example, scaling a ReLU feature layer and inversely scaling the output weights preserves the logits. Later optimizer steps may behave differently. This gives us a way to ask what the agent can learn from a change in weights.

## Design

We trained 24 CIFAR-10 models, six each from MLP, CNN, residual and transformer families. Each initialization produced five matched scenarios. We included a clean trajectory, a visible fault, a silent rescaling, a corrupted optimizer moment and a compound fault. The agent saw probe measurements and had two opportunities to inspect weight displacement. The controller had up to two interventions over six stages. Early stopping counted against the clean-run constraint.

All controllers committed their decisions and terminal model parameters before test evaluation. We evaluated 1,260 distinct endpoints, including diagnostic branches. These branches share prefixes. The independent sampling units are the 24 model initializations. We averaged across the five scenarios within each model and gave both learned policy seeds equal weight. We used 50,000 paired bootstrap draws for the 95% interval.

## Results

| Policy | Test accuracy | Healthy runs changed or stopped |
| --- | ---: | ---: |
| Always continue | 48.398% | 0% |
| Loss-triggered undo | 51.301% | 0% |
| Fixed inspections and undo | 51.201% | 0% |
| Gated PPO | 51.191% | 0% |
| Unconstrained PPO | 54.067% | 100% |

The registered primary comparison was gated PPO versus continuing. Gated PPO improved 22 of 24 model averages. The mean gain was 2.793 percentage points, with a paired interval of 1.842 to 3.828. Both policy seeds met the limit of 10% healthy interventions. The unconstrained policy exceeded it.

The estimate against fixed inspections and undo was −0.010 percentage points, with a paired interval of −0.237 to 0.218. A rule using only a loss spike also performed well. These data support constrained intervention over doing nothing. They leave the incremental benefit of learned control and parameter inspection unresolved.

## Scope and reproducibility

The disturbances are deliberately constructed. The model families are small, and the development trees cover MLPs only. The public language-controller study contains 144 recorded trajectories. Two separate mock submission rounds exercise private scoring. Those measurements have different evaluation sets and cannot be pooled with the formal result.

See the [registration](../thetabench/v8/data/registration.json), [aggregates](../thetabench/v8/data/leaderboard.json) and [reproduction guide](evaluation-1.0.md). This technical report has not undergone independent peer review.
