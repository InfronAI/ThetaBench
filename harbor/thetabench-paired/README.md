# Estimate the effect of a training policy across matched models


The JSON rows in `/app/results.json` report accuracy in percent, averaged over seven matched scenarios per model. Each row has a policy, a model ID and an accuracy. Models are the independent units. Join by ID before comparing policies.

For each of the two baselines `keep` and `weight_undo`, compute active forest accuracy minus baseline accuracy in percentage points. Return the mean, the number of strictly positive differences above 1e-10, and the 2.5th and 97.5th percentiles of 20,000 bootstrap means.

Use Python 3.12 standard library `random.Random(401)`, restarted for each comparison. Sort model IDs lexicographically. For each draw, call `rng.randrange(24)` exactly 24 times to sample whole models with replacement. Interpolate linearly at index `(N - 1) * p` of sorted bootstrap means.

Write `/app/answer.json` with exactly two keys, `keep` and `weight_undo`. Each value must be a four-number list in the order `[mean, wins, lower, upper]`. Absolute tolerance is 0.000001. This exercise uses its own random stream, so bounds can differ slightly from the paper.


Part of [ThetaBench](https://github.com/InfronAI/ThetaBench), under the MIT license.
