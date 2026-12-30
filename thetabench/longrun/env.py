"""Exact eight-action replay or live training. One action never exposes future outcomes."""

import numpy as np

from ..envs import Base
from ..protocol import identity, load, require, sha
from .spec import ACTS, ARCHS, CHANGES, DIM, HERE, OPTS, PUBLIC, case, done, key, tasks, validate


def read_episode(public, c):
    obj = load(public / f"{c['seed']}.json")
    require(
        obj["source"] == {name: sha(HERE / name) for name in ("spec.py", "engine.py", "build.py")}
        and obj["data"]["case"] == c
        and obj["id"] == identity(obj["data"]),
        "Changed action tree",
    )
    return validate(obj["data"])


class LongRun(Base):
    """At most two inspections and two interventions. Stop evaluates the current model."""

    def __init__(
        self, split="train", backend="replay", device="cpu", queries=2, public=PUBLIC, custom=None
    ):
        super().__init__(DIM, len(ACTS))
        require(
            backend in ("live", "replay") and type(queries) is int and 0 <= queries <= 6,
            "Bad environment option",
        )
        require(custom is None or backend == "live", "Custom episodes require live execution")
        self.device, self.backend, self.queries = device, backend, queries
        self.tasks = tasks(split)
        if custom is not None:
            self.tasks = [case(**custom)]
        if backend == "replay":
            self.replay = [read_episode(public, c) for c in self.tasks]
        self.close()

    def state(self):
        c = self.c
        return np.asarray(
            [
                self.t,
                (c["steps"] - 32 - 64 * (5 - self.t)) / c["steps"],
                self.queries - len(self.inspected),
                2 - len(self.changed),
                int(self.paid),
                *self.signal[:14],
                *(self.signal[14:] if self.paid else [0.0] * 4),
                *(int(c["arch"] == name) for name in ARCHS),
                int(c["dataset"] == 100),
                *(int(c["optimizer"] == name) for name in OPTS),
                int(c["steps"] == 5120),
                1 + self.path[-1] if self.path else 0,
                1 + self.changed[-1] if self.changed else 0,
                self.denied,
            ],
            np.float32,
        )

    def reset(self, *, seed=None, options=None):
        self.close()
        i = self.start(seed, options, len(self.tasks))
        self.c = self.tasks[i]
        self.t = self.denied = 0
        self.path = self.changed = self.inspected = ()
        self.paid = False
        if self.backend == "replay":
            self.record = self.replay[i]
            self.signal = self.record["nodes"]["s"]
        else:
            from .engine import Engine

            self.engine = Engine(self.c, self.device)
            self.signal = self.engine.observe(0)
        return self.state(), {}

    def step(self, action):
        a = self.check(action)
        info = {}
        if a == 2:
            if not self.paid and len(self.inspected) < self.queries:
                self.paid = True
                self.inspected += (self.t,)
                if self.engine:
                    self.signal = [*self.signal, *self.engine.inspect()]
                return self.state(), 0.0, False, False, {"charged": 1}
            a = 0
            self.denied += 1
            info["denied"] = True
        if a in CHANGES:
            self.changed += (self.t,)
        self.path += (a,)
        self.done = done(self.path)
        if self.engine:
            v = self.engine.transition(self.path)
        else:
            v = self.record["ends" if self.done else "nodes"][key(self.path)]
        if self.done:
            info.update(
                **v,
                path=list(self.path),
                inspected=list(self.inspected),
                interventions=list(self.changed),
                refused=self.denied,
                early_stop=a == 7,
            )
            return self.state(), v["correct"] / 4167, True, False, info
        self.t += 1
        self.paid = False
        self.signal = v
        return self.state(), 0.0, False, False, info

    def close(self):
        self.engine = self.record = self.signal = None
        self.done = True
