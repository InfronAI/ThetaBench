import numpy as np
from ..protocol import require

DRAWS = 50_000
FLIPS = 100_000
BLOCK = 1024


def sample(values):
    d = np.asarray(values, dtype=np.float64)
    require(d.ndim == 1 and len(d) > 1 and np.isfinite(d).all(), "Need finite seed means")
    return d


def interval(values, draws=DRAWS):
    d = sample(values)
    require(type(draws) is int and draws > 0, "Invalid sample size")
    if np.ptp(d) == 0:
        return [float(d[0])] * 2
    rng = np.random.default_rng(401)
    estimates = np.empty(draws)
    for i in range(0, draws, BLOCK):
        n = min(BLOCK, draws - i)
        estimates[i : i + n] = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def paired(values, *, draws=DRAWS, flips=FLIPS, exact=None):
    d = sample(values)
    n = len(d)
    if exact is None:
        exact = n <= 16
    require(not exact or n <= 16, "Exact enumeration limited to 16 seeds")
    size = 2**n if exact else flips
    require(type(size) is int and size > 0, "Invalid randomization count")
    extreme = 0
    rng = np.random.default_rng(61401)
    for i in range(0, size, BLOCK):
        m = min(BLOCK, size - i)
        if exact:
            bits = (np.arange(i, i + m)[:, None] >> np.arange(n)) & 1
        else:
            bits = rng.integers(2, size=(m, n), dtype=np.int8)
        null = (d * (2 * bits - 1)).mean(1)
        extreme += int((abs(null) >= abs(d.mean()) - 1e-12).sum())
    return {
        "n": n,
        "seed_deltas": d.tolist(),
        "mean": float(d.mean()),
        "interval": interval(d, draws),
        "wins": int((d > 1e-10).sum()),
        "ties": int((abs(d) <= 1e-10).sum()),
        "losses": int((d < -1e-10).sum()),
        "method": "exact" if exact else "monte_carlo",
        "replicates": size,
        "p": extreme / size if exact else (extreme + 1) / (size + 1),
    }
