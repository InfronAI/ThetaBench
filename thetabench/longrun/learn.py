import numpy as np
from .spec import ACTS


def sample(env):
    rng = np.random.default_rng(8211)
    examples = []
    for i in range(512):
        x, _ = env.reset(seed=i)
        while True:
            examples.append(x)
            x, _, stop, _, _ = env.step(int(rng.integers(len(ACTS))))
            if stop:
                break
    return np.stack(examples)
