import numpy as np
import gymnasium as gym


def standardizer(x):
    mean = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1
    return {"mean": mean.tolist(), "scale": scale.tolist()}


def normalize(x, scale):
    return np.clip((x - scale["mean"]) / scale["scale"], -6, 6).astype(np.float32)


def ridge(x, y):
    """Predict only within-state advantages, with an unpenalized intercept."""
    std = standardizer(x)
    z = normalize(x, std).astype(np.float64)
    targets = y - y.mean(axis=1, keepdims=True)
    bias = targets.mean(axis=0)
    center = z.mean(axis=0)
    z -= center
    w = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (targets - bias))
    return {"std": std, "w": w.tolist(), "b": (bias - center @ w).tolist()}


def linear(p, x):
    return normalize(x, p["std"]) @ np.asarray(p["w"]) + p["b"]


def action(actor, x):
    if actor["method"] == "ridge":
        return int(linear(actor["stages"][int(x[0])], x).argmax())
    z = normalize(x, actor["std"])
    for i, (w, b) in enumerate(actor["layers"]):
        z = np.asarray(w, dtype=np.float32) @ z + np.asarray(b, dtype=np.float32)
        if i + 1 < len(actor["layers"]):
            z = np.maximum(z, 0) if actor["method"] == "dqn" else np.tanh(z)
    return int(z.argmax())


class Scale(gym.Wrapper):
    def __init__(self, env, std):
        super().__init__(env)
        self.std = std

    def reset(self, **kw):
        x, meta = super().reset(**kw)
        return normalize(x, self.std), meta

    def step(self, a):
        x, reward, done, limited, info = super().step(a)
        return (
            normalize(x, self.std),
            float(25 * (reward - 0.35)) if done else 0.0,
            done,
            limited,
            info,
        )
