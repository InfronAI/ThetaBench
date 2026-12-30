"""Real Adam/AdamW/SGD transitions. Rollbacks restore the optimizer and persistent controls."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from lab import accuracy
from train import batches

from ..engine import freeze, training
from ..protocol import require
from ..v3.engine import model
from ..v3.observe import probe
from ..v4.sense import displacement
from .spec import CHANGES, STAGES, TAIL, case, done, key, validate


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 4, 4), nn.GroupNorm(4, 24), nn.ReLU())
        self.branch = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
        )
        self.out = nn.Linear(24, 32)

    def forward(self, x):
        h = self.stem(x)
        return self.out((h + self.branch(h)).relu().mean((2, 3))).relu()


class PatchTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, 32, 8, 8)
        self.position = nn.Parameter(torch.randn(1, 16, 32) * 0.01)
        self.block = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0.0, batch_first=True, norm_first=True
        )
        self.out = nn.Linear(32, 32)

    def forward(self, x):
        seq = self.patches(x).flatten(2).transpose(1, 2) + self.position
        return self.out(self.block(seq).mean(1)).relu()


def build(c, device):
    if c["arch"] in ("cnn", "mlp", "pool"):
        return model(c, device)
    torch.manual_seed(c["seed"])
    body = Residual() if c["arch"] == "resnet" else PatchTransformer()
    return nn.Sequential(body, nn.Linear(32, c["dataset"])).to(device)


class Engine:
    def __init__(self, c, device):
        self.c = case(**c)
        self.train, self.valid = training(c["dataset"], device)
        self.prefix = c["steps"] - 64 * STAGES - TAIL
        self.net = build(c, device)
        self.lr = 0.025 if c["optimizer"] == "sgd" else 0.003
        self.clip = False
        self.retained = 0
        self.opt = self.optimizer()
        # One immutable order. Splitting a trajectory or restoring a snapshot never replays data.
        stream = batches(len(self.train[1]), 64, c["seed"], device)
        self.indices = [next(stream) for _ in range(c["steps"])]
        self.advance(0, self.prefix, "ok")

    def optimizer(self):
        if self.c["optimizer"] == "sgd":
            return torch.optim.SGD(self.net.parameters(), lr=self.lr, momentum=0.9)
        if self.c["optimizer"] == "adamw":
            return torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        return torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def save(self):
        return (
            freeze(self.net.state_dict()),
            deepcopy(self.opt.state_dict()),
            self.lr,
            self.clip,
            self.retained,
        )

    def restore(self, s):
        self.net.load_state_dict(s[0])
        self.opt.load_state_dict(deepcopy(s[1]))
        self.lr, self.clip, self.retained = s[2:]
        self.opt.zero_grad(set_to_none=True)

    def advance(self, offset, n, event):
        x, y = self.train
        self.net.train()
        self.opt.param_groups[0]["lr"] = self.lr * (8 if event == "rate" else 1)
        for j in range(offset, offset + n):
            ids = self.indices[j]
            image, target = x[ids], y[ids]
            if event == "input":
                image = image * 6
            if event == "labels":
                target = (target + 1) % self.c["dataset"]
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.net(image), target)
            (loss * (32 if event == "gradient" else 1)).backward()
            if self.clip:
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        self.opt.param_groups[0]["lr"] = self.lr
        self.opt.zero_grad(set_to_none=True)
        self.net.eval()
        self.retained += n
        if event == "silent":
            k = {"mlp": "head.0", "cnn": "fc.4", "pool": "fc.4"}.get(self.c["arch"], "out")
            state = self.net.state_dict()
            for suffix in (".weight", ".bias"):
                state["0." + k + suffix].mul_(16)
            state["1.weight"].div_(16)
        if event == "moment":
            first = "momentum_buffer" if self.c["optimizer"] == "sgd" else "exp_avg"
            for v in self.opt.state.values():
                v[first].mul_(-8.0)
        require(bool(torch.isfinite(loss)), "Long-run loss diverged")

    def observe(self, t):
        offset = self.prefix + 64 * t
        self.before_stage = self.save()
        self.advance(offset, 48, "ok")
        self.before_risk = self.save()
        self.advance(offset + 48, 16, self.c["events"][t])
        self.after = freeze(self.net.state_dict())
        before = probe(self.net, self.before_risk[0], self.train)
        after = probe(self.net, self.after, self.train)
        self.base = [
            *after,
            *(a - b for a, b in zip(after, before, strict=True)),
            self.lr,
            int(self.clip),
        ]
        return list(self.base)

    def inspect(self):
        return displacement(self.before_risk[0], self.after)

    def transition(self, path):
        action = path[-1]
        if action == 1:
            self.restore(self.before_risk)
        elif action == 3:
            self.lr *= 0.5
            self.opt.param_groups[0]["lr"] = self.lr
        elif action == 4:
            self.opt = self.optimizer()
        elif action == 5:
            self.clip = True
        elif action == 6:
            self.restore(self.before_stage)
        else:
            require(action in (0, 7), "Use inspect before choosing an intervention")
        if not done(path):
            return self.observe(len(path))
        executed = self.prefix + 64 * len(path)
        if action != 7:
            for t in range(len(path), STAGES):
                self.advance(self.prefix + 64 * t, 48, "ok")
                self.advance(self.prefix + 64 * t + 48, 16, self.c["events"][t])
            self.advance(self.prefix + 64 * STAGES, TAIL, "ok")
            executed = self.c["steps"]
        correct = round(accuracy(self.net, self.valid, 256) * 4167 / 100)
        return {"updates": executed, "retained": self.retained, "correct": correct}


def materialize(c, device):
    engine = Engine(c, device)
    nodes, ends = {}, {}

    def branch(path, obs):
        nodes[key(path)] = [*obs, *engine.inspect()]
        checkpoint = engine.save()
        before_stage, before_risk = engine.before_stage, engine.before_risk
        for action in (0, *CHANGES, 7):
            engine.restore(checkpoint)
            engine.before_stage, engine.before_risk = before_stage, before_risk
            p = (*path, action)
            value = engine.transition(p)
            if done(p):
                ends[key(p)] = value
            else:
                branch(p, value)

    branch((), engine.observe(0))
    return validate({"case": c, "nodes": nodes, "ends": ends})
