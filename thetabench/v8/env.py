"""Replay and live modes share the LongRun action semantics."""

from ..envs import Base
from ..longrun.env import LongRun
from ..longrun.spec import ACTS, DIM
from ..protocol import require
from .trees import PUBLIC, rows, tasks


class Control(LongRun):
    def __init__(self, split="train", public=PUBLIC, backend="replay", device="cpu"):
        Base.__init__(self, DIM, len(ACTS))
        require(backend in ("replay", "live"), "Bad backend")
        self.device, self.backend, self.queries = device, backend, 2
        self.tasks = tasks(split)
        if backend == "replay":
            self.replay = rows(split, public)
        self.close()

    @classmethod
    def from_rows(cls, episodes):
        obj = cls.__new__(cls)
        Base.__init__(obj, DIM, len(ACTS))
        obj.device, obj.backend, obj.queries = "cpu", "replay", 2
        obj.replay = episodes
        obj.tasks = [r["case"] for r in episodes]
        obj.close()
        return obj

    def step(self, a):
        x, r, d, tr, info = super().step(a)
        if d:
            info.update(
                saved=self.c["steps"] - info["updates"],
                intervened=bool(info["early_stop"] or info["interventions"]),
            )
        return x, r, d, tr, info
