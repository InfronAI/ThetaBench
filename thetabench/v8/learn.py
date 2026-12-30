"""Compare interaction learning, healthy-episode cost constraints, and a hard evidence gate."""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np

from ..judge import once
from ..longrun.learn import sample
from ..longrun.spec import ARCHS, CHANGES, done, histories, key
from ..protocol import identity, load, require, sha
from ..v2.fit import Scale, action, linear, normalize, ridge, standardizer
from .calibrate import read
from .env import Control
from .trees import HERE, PUBLIC, tasks

SEEDS = (801, 802)
KINDS = ("dqn", "ppo", "dual", "gated")
STEPS = 24576
NAMES = ("keep", "probe", "undo", "ridge", *(f"{kind}{seed}" for kind in KINDS for seed in SEEDS))
TOOLS = (0, *CHANGES, 7)


def alarm(x, gates):
    thresholds = gates[ARCHS[int(x[23:28].argmax())]]
    return bool(
        x[11] > thresholds[0] or (x[4] and (x[21] > thresholds[1] or x[22] > thresholds[2]))
    )


def project(x, gates, proposed):
    if x[0] in (1, 4) and not x[4] and x[2] > 0:
        return 2
    if proposed == 2 or not alarm(x, gates):
        return 0
    return proposed


def decide(k, x, agents):
    gates = agents["gates"]
    if k == "keep":
        return 0
    if k == "probe":
        return int(alarm(x, gates))
    if k == "undo":
        return project(x, gates, 1)
    if k == "ridge":
        return project(x, gates, TOOLS[int(linear(agents["ridge"], x).argmax())])
    a = action(agents["actors"][k], x)
    return project(x, gates, a) if k.startswith("gated") else a


class Constrained(gym.Wrapper):
    """The dual learner uses health labels only after a training episode has ended."""

    def __init__(self, env, kind, gates):
        super().__init__(env)
        self.kind, self.gates = kind, gates
        self.price = 0.0
        self.health = []
        self.trace = []

    def step(self, a):
        if self.kind == "gated":
            a = project(self.env.state(), self.gates, int(a))
        x, r, d, t, info = self.env.step(a)
        if d and self.kind == "dual" and self.env.c["events"] == ["ok"] * 6:
            cost = int(info["intervened"])
            r -= cost * self.price
            self.health.append(cost)
            if len(self.health) == 32:
                rate = sum(self.health) / 32
                self.price = float(np.clip(self.price + 0.035 * (rate - 0.05), 0, 0.30))
                self.trace.append([rate, self.price])
                self.health.clear()
        return x, r, d, t, info


def coast(prefix, a):
    h = (*prefix, a)
    while not done(h):
        h = (*h, 0)
    return key(h)


def full_tree(env):
    # Immediate action at a node followed by keep. Only training counterfactuals.
    states = []
    labels = []
    for i, row in enumerate(env.replay):
        for h in histories():
            if done(h):
                continue
            x, _ = env.reset(options={"index": i})
            for a in h:
                if x[0] in (1, 4):
                    env.step(2)
                x = env.step(a)[0]
            if x[0] in (1, 4):
                x = env.step(2)[0]
            states.append(x)
            labels.append([row["ends"][coast(h, a)]["correct"] for a in TOOLS])
    return ridge(np.asarray(states), np.asarray(labels) / 4167)


def fit(env, gates, kind, seed):
    import torch
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)
    x = sample(env)
    std = standardizer(x)
    wrapper = Constrained(env, kind, gates)
    opts = {
        "policy": "MlpPolicy",
        "env": Scale(wrapper, std),
        "batch_size": 64,
        "learning_rate": 0.001,
        "seed": seed,
        "gamma": 1.0,
        "device": "cpu",
        "policy_kwargs": {"net_arch": [32, 32]},
    }
    dqn = kind == "dqn"
    if dqn:
        learner = DQN(
            **opts,
            learning_starts=256,
            buffer_size=STEPS,
            train_freq=4,
            gradient_steps=2,
            exploration_fraction=0.4,
            target_update_interval=256,
        )
    else:
        learner = PPO(**opts, n_steps=256, n_epochs=5, ent_coef=0.01)
    learner.learn(total_timesteps=STEPS)
    require(learner.num_timesteps == STEPS, "RL budget")
    p = learner.policy
    modules = list(p.q_net.q_net) if dqn else list(p.mlp_extractor.policy_net) + [p.action_net]
    policy = {
        "method": "dqn" if dqn else "ppo",
        "seed": seed,
        "kind": kind,
        "steps": STEPS,
        "dual": wrapper.trace,
        "std": std,
        "layers": [
            [m.weight.detach().tolist(), m.bias.detach().tolist()]
            for m in modules
            if isinstance(m, torch.nn.Linear)
        ],
    }
    expected = learner.predict(normalize(x, std), deterministic=True)[0]
    require(np.array_equal(expected, [action(policy, v) for v in x]), "Nonportable network")
    return policy


def load_agents(public=PUBLIC, work=None):
    src = {name: sha(HERE / f"{name}.py") for name in ("learn", "env", "calibrate", "trees")}
    src["train"] = identity(
        [sha(public / f"train-{i:02d}.json") for i, _ in enumerate(tasks("train"))]
    )
    gates = read(public)
    path = public / "agents.json"
    if work:
        env = Control(public=public)
        actors = {}
        for kind in KINDS:
            for seed in SEEDS:
                k = f"{kind}{seed}"
                f = work / f"{k}.json"
                if not f.is_file():
                    once(f, {"source": src, "gates": gates, "actor": fit(env, gates, kind, seed)})
                item = load(f)
                require(item["source"] == src and item["gates"] == gates, "Stale model")
                actors[k] = item["actor"]
                print("Verified", k, STEPS, flush=True)
        doc = {"source": src, "gates": gates, "actors": actors, "ridge": full_tree(env)}
        once(path, {"id": identity(doc), "agents": doc})
        env.close()
    obj = load(path)
    doc = obj["agents"]
    require(
        obj["id"] == identity(doc)
        and doc["source"] == src
        and doc["gates"] == gates
        and tuple(doc["actors"]) == NAMES[4:],
        "Wrong policy group",
    )
    for name, model in doc["actors"].items():
        require(
            name == model["kind"] + str(model["seed"]) and model["steps"] == STEPS,
            "Wrong RL seed or budget",
        )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    print("Policies", identity(load_agents(a.public, a.work)))
