# A Weight-Space-Aware Benchmark for Autonomous Neural Network Training

ThetaBench 1.1 · Technical report · Diagnose

## Research question

Training loss can hide faults. A compensating rescaling of two neighboring layers preserves predictions while changing the weights. Corrupting Adam's running moments can preserve both the weights and the predictions. We ask whether access to internal signals helps an agent make useful interventions under a strict limit on disruptions to healthy training.

## Protocol

We trained 24 CIFAR-10 classifiers, six each from MLP, CNN, residual and patch transformer families. Each initial model generated seven matched runs. One was healthy. The others experienced a corrupted batch, a persistent learning rate surge, a persistent gradient surge, silent rescaling, corrupted optimizer moments or a composite fault. Public training pairs, calibration models and formal initializations use separate seeds.

At six checkpoints a policy observes probe statistics and gradient summaries. Two paid inspections reveal aligned changes in the weights and optimizer moments. After two interventions training finishes automatically. Stopping early also counts against the health constraint. The agent receives no test feedback. The evaluator locks decisions and terminal parameters before scoring 1,778 endpoints on 10,000 test images. Diagnostic branches share prefixes.

## Registered comparisons

Each of the 24 initializations contributes one average over seven scenarios. We resample whole initializations 50,000 times for paired percentile intervals. The registered active forest must satisfy the 10% clean-run constraint and have a positive lower confidence bound against each of three specified baselines.

| Policy | Test accuracy | Healthy interventions |
| --- | ---: | ---: |
| Always continue | 32.567% | 0% |
| Free probe and undo | 33.846% | 0% |
| Weight-based undo | 34.141% | 0% |
| Full inspection and undo | 35.870% | 0% |
| Active forest | 37.036% | 0% |
| Gated PPO | 38.322% | 0% |
| Fixed forest | 38.741% | 0% |
| Unconstrained PPO | 47.296% | 100% |

The active forest gained 4.469 percentage points over always continuing, with a 95% interval of 3.207 to 5.827. Its gains over the free probe and weight-based undo were 3.190 and 2.895 points respectively. Both intervals excluded zero. All three registered comparisons passed and no clean run was disturbed.

## What helped?

Adding optimizer measurements to fixed rollback improved accuracy by 1.729 points, with a paired interval of 0.816 to 2.743. Replacing rollback with a forest choosing among remedies added 2.872 points. Choosing when to inspect reduced mean accuracy by 1.705 points relative to fixed inspections, with an interval of −3.164 to −0.285. These are secondary comparisons. The data favor fixed inspection times on average in this setting.

The data cover small models and constructed disturbances. Zero observed disruptions in 24 clean runs does not establish a population rate below 10%. The two private trial rounds include CIFAR-100 and measure validation accuracy on separate schedules. Their scores should be interpreted separately. Archived aggregates cannot independently authenticate private measurements. This technical report has not undergone independent peer review.

[Registration](../thetabench/v11/data/registration.json) · [Aggregates](../thetabench/v11/data/leaderboard.json) · [Reproduction](evaluation.md) · [Earlier study](study-1.0.md)
