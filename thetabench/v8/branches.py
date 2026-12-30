"""Expand only requested branches. The tree stores no endpoint labels."""

import numpy as np

from ..longrun.spec import done
from ..protocol import require
from .env import Control
from .learn import NAMES, TOOLS, coast, decide
from .protocol import PROBES


def encode(h):
    return "/".join(f"{e}-{a}" for e, a in h)


class Branches:
    def __init__(self, engine):
        self.e = engine
        self.states = {(): engine.save()}
        self.observed = {}
        self.terminal = {}

    def node(self, prefix, event):
        k = (prefix, event)
        if k not in self.observed:
            r = self.e
            r.restore(self.state(prefix))
            r.c["events"][len(prefix)] = event
            signal = [*r.observe(len(prefix)), *r.inspect()]
            self.observed[k] = (signal, r.before_stage, r.before_risk, r.save())
        return self.observed[k]

    def state(self, h):
        if h not in self.states:
            r = self.e
            event, a = h[-1]
            _, start, risk, post = self.node(h[:-1], event)
            if a in (0, 1, 6, 7):
                self.states[h] = {0: post, 1: risk, 6: start, 7: post}[a]
            else:
                r.restore(post)
                if a == 3:
                    r.lr *= 0.5
                    r.opt.param_groups[0]["lr"] = r.lr
                elif a == 4:
                    r.opt = r.optimizer()
                elif a == 5:
                    r.clip = True
                else:
                    raise ValueError("Bad control")
                self.states[h] = r.save()
        return self.states[h]

    def finish(self, h):
        from ..engine import freeze

        if h not in self.terminal:
            r = self.e
            r.restore(self.state(h))
            if h[-1][1] != 7:
                require(len(h) == 6, "Incomplete path")
                r.advance(5088, 32, "ok")
            self.terminal[h] = (freeze(r.net.state_dict()), r.retained)
        return self.terminal[h]


def play(c, plans, agents, observe, finish):
    t, events = plans
    signals = {}
    ends = {}
    choices = {}
    experiments = {}
    seen = {}
    free = {}
    for label, ev in events.items():

        def history(s, ev=ev):
            return tuple(zip(ev, map(int, s[1:]), strict=False))

        class Nodes:
            def __getitem__(self, s, ev=ev):
                h = history(s)
                event = ev[len(h)]
                k = encode((*h, (event, 8)))
                if k not in signals:
                    z = observe(k, h, event)
                    require(len(z) == 18 and np.isfinite(z).all(), "Invalid observation")
                    alias = (h, "ok" if event in ("silent", "moment") else event)
                    require(free.setdefault(alias, z[:14]) == z[:14], "Invisible event leaked")
                    signals[k] = z
                return signals[k]

        class Ends:
            def __getitem__(self, s, ev=ev):
                h = history(s)
                actions = [a for _, a in h]
                require(done(actions), "Nonterminal action")
                early = actions[-1] == 7
                updates = 4704 + len(h) * 64 if early else 5120
                retained = updates - 16 * actions.count(1) - 64 * actions.count(6)
                if not early:
                    h += tuple((e, 0) for e in ev[len(h) :])
                code = encode(h)
                if code not in ends:
                    finish(len(ends), h, retained)
                    ends[code] = len(ends)
                return {"index": ends[code], "correct": 0, "updates": updates, "retained": retained}

        row = {"case": c, "nodes": Nodes(), "ends": Ends()}
        env = Control.from_rows([row])
        group = {}
        for name in NAMES:
            x, _ = env.reset(options={"index": 0})
            visible = ()
            commands = []
            while True:
                visible += (x.tobytes(),)
                a = decide(name, x.copy(), agents)
                require(seen.setdefault((name, visible), a) == a, "Controller used hidden state")
                commands.append(a)
                x, _, d, _, info = env.step(a)
                if d:
                    break
            info.pop("correct")
            require(
                len(info["inspected"]) <= 2
                and len(info["interventions"]) <= 2
                and len(commands) <= 8,
                "Exceeded budget",
            )
            group[name] = {**info, "commands": commands}
        env.close()
        choices[label] = group
        if label in PROBES:
            experiments[label] = {str(a): row["ends"][coast((0,) * t, a)] for a in TOOLS}
            for item in experiments[label].values():
                del item["correct"]
            require(
                experiments[label]["0"]["index"] == group["keep"]["index"], "Unmatched base path"
            )
    return {"signals": signals, "choices": choices, "tools": experiments, "ends": ends}


def build(c, plans, agents, device):
    from ..longrun.engine import Engine
    from ..v7.engine import digest

    tree = Branches(Engine(c, device))
    anchor = digest(tree.states[()][0])
    weights = {}

    def observe(k, h, event):
        z, _, before, after = tree.node(h, event)
        i = counter.setdefault(k, len(counter))
        for label, state in (("pre", before[0]), ("post", after[0])):
            for name, v in state.items():
                weights[f"n{i}.{label}.{name}"] = v.clone().contiguous()
        return z

    def finish(i, h, retained):
        w, steps = tree.finish(h)
        require(steps == retained, "Discarded update count")
        for name, v in w.items():
            weights[f"e{i}.{name}"] = v.clone().contiguous()

    counter = {}
    record = play(c, plans, agents, observe, finish)
    return {"case": c, "anchor": anchor, "record": record}, weights


def replay(obj, plans, agents):
    trace = obj["record"]
    require(
        play(obj["case"], plans, agents, lambda k, h, e: trace["signals"][k], lambda i, h, n: None)
        == trace,
        "Trace drift",
    )
