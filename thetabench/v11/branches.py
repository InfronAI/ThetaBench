"""Lazy multi-pathology branch materialization with zero-leakage telemetry assertions."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from torch import Tensor

from ..protocol import require
from .engine import DiagnoseEngine, Snapshot
from .env import DiagnoseEnv
from .learn import NAMES, decide
from .protocol import PROBES
from .spec import (
    BLOCK,
    NODE_SIGNAL_LEN,
    RISK,
    STAGES,
    TAIL,
    TOOLS,
    CaseSpec,
    done,
)
from .telemetry import extract_moments

StepToken = tuple[str, int]
History = tuple[StepToken, ...]


def encode(h: History) -> str:
    return "/".join(f"{e}-{a}" for e, a in h)


def coast(prefix: tuple[int, ...], action: int) -> str:
    p = (*prefix, action)
    while not done(p):
        p = (*p, 0)
    return "s" + "".join(map(str, p))


class Branches:
    """Caches shared causal prefixes across all 7 matched scenarios of a base seed."""

    def __init__(self, engine: DiagnoseEngine) -> None:
        self.e: DiagnoseEngine = engine
        self.states: dict[History, Snapshot] = {(): engine.save()}
        self.observed: dict[tuple[History, str], tuple[list[float], Snapshot, Snapshot, Snapshot]] = {}
        self.terminal: dict[History, tuple[dict[str, Tensor], int]] = {}

    def _set_schedule(self, events: list[str]) -> None:
        padded = events + ["ok"] * (STAGES - len(events))
        self.e.c["events"] = padded[:STAGES]

    def node(self, prefix: History, event: str) -> tuple[list[float], Snapshot, Snapshot, Snapshot]:
        k = (prefix, event)
        if k not in self.observed:
            r = self.e
            r.restore(self.state(prefix))
            t = len(prefix)
            self._set_schedule([e for e, _ in prefix] + [event])
            obs = r.observe(t)
            paid = r.inspect(t)
            signal = [*obs, *paid]
            self.observed[k] = (signal, r.before_stage, r.before_risk, r.save())
        return self.observed[k]

    def state(self, h: History) -> Snapshot:
        if h not in self.states:
            r = self.e
            event, a = h[-1]
            _, start, risk, post = self.node(h[:-1], event)
            if a in (0, 1, 6, 7):
                self.states[h] = {0: post, 1: risk, 6: start, 7: post}[a]
            else:
                r.restore(post)
                self._set_schedule([e for e, _ in h])
                r.apply_action(a)
                self.states[h] = r.save()
        return self.states[h]

    def finish(self, h: History) -> tuple[dict[str, Tensor], int]:
        from ..engine import freeze

        if h not in self.terminal:
            r = self.e
            r.restore(self.state(h))
            self._set_schedule([e for e, _ in h])
            if h[-1][1] != 7:
                require(len(h) == STAGES, "Incomplete non-stopped history")
                r.advance(
                    r.prefix + BLOCK * STAGES,
                    TAIL,
                    r.active_regimes(STAGES, include_current_risk=False),
                )
            self.terminal[h] = (freeze(r.net.state_dict()), r.retained)
        return self.terminal[h]


def play(
    c: CaseSpec,
    plans: tuple[int, dict[str, list[str]]],
    agents: dict[str, Any],
    observe_fn: Callable[[str, History, str], list[float]],
    finish_fn: Callable[[int, History, int], None],
) -> dict[str, Any]:
    fault_stage, events_map = plans
    signals: dict[str, list[float]] = {}
    ends: dict[str, int] = {}
    choices: dict[str, dict[str, Any]] = {}
    experiments: dict[str, dict[str, Any]] = {}
    seen_decisions: dict[tuple[str, bytes], int] = {}
    free_invariance: dict[tuple[History, str], list[float]] = {}
    weight_invariance: dict[tuple[History, str], list[float]] = {}

    for label, ev in events_map.items():

        def to_history(s_key: str, ev_list: list[str] = ev) -> History:
            return tuple(zip(ev_list, map(int, s_key[1:]), strict=False))

        class LazyNodes(dict[str, list[float]]):
            def __getitem__(self, s_key: str) -> list[float]:
                h = to_history(s_key)
                cur_ev = ev[len(h)]
                code = encode((*h, (cur_ev, 8)))
                if code not in signals:
                    z = observe_fn(code, h, cur_ev)
                    require(
                        len(z) == NODE_SIGNAL_LEN and bool(np.isfinite(z).all()),
                        "Malformed node observation",
                    )
                    free_alias = (h, "ok" if cur_ev in ("silent", "moment") else cur_ev)
                    require(
                        free_invariance.setdefault(free_alias, z[:16]) == z[:16],
                        "Free probe leaked silent or moment fault",
                    )
                    weight_alias = (h, "ok" if cur_ev == "moment" else cur_ev)
                    require(
                        weight_invariance.setdefault(weight_alias, z[:20]) == z[:20],
                        "Weight-only telemetry leaked optimizer-moment fault",
                    )
                    signals[code] = z
                return signals[code]

        class LazyEnds(dict[str, dict[str, int]]):
            def __getitem__(self, s_key: str) -> dict[str, int]:
                h = to_history(s_key)
                actions = [a for _, a in h]
                require(done(actions), "Non-terminal action sequence")
                early = actions[-1] == 7
                updates = c["steps"] - TAIL - BLOCK * (STAGES - len(h)) if early else c["steps"]
                retained = updates - RISK * actions.count(1) - BLOCK * actions.count(6)
                full_h = h if early else h + tuple((e, 0) for e in ev[len(h) :])
                code = encode(full_h)
                if code not in ends:
                    finish_fn(len(ends), full_h, retained)
                    ends[code] = len(ends)
                return {"index": ends[code], "correct": 0, "updates": updates, "retained": retained}

        row_case = {**c, "events": list(ev)}
        row = {"case": row_case, "nodes": LazyNodes(), "ends": LazyEnds()}
        env = DiagnoseEnv.from_rows([row])
        group: dict[str, Any] = {}
        for name in NAMES:
            x, _ = env.reset(options={"index": 0})
            vis = b""
            commands: list[int] = []
            while True:
                vis += x.tobytes()
                a = decide(name, x.copy(), agents)
                require(
                    seen_decisions.setdefault((name, vis), a) == a,
                    f"Controller {name} depended on hidden state",
                )
                commands.append(a)
                x, _, d, _, info = env.step(a)
                if d:
                    break
            info.pop("correct")
            require(
                len(info["inspected"]) <= 2
                and len(info["interventions"]) <= 2
                and len(commands) <= 8,
                "Controller exceeded episode budget",
            )
            group[name] = {**info, "commands": commands}
        env.close()
        choices[label] = group

        if label in PROBES:
            probe_ends = {str(a): dict(row["ends"][coast((0,) * fault_stage, a)]) for a in TOOLS}
            for item in probe_ends.values():
                item.pop("correct", None)
            require(
                probe_ends["0"]["index"] == group["keep"]["index"],
                "Oracle keep probe diverged from keep controller",
            )
            experiments[label] = probe_ends

    return {"signals": signals, "choices": choices, "tools": experiments, "ends": ends}


def build(
    c: CaseSpec,
    plans: tuple[int, dict[str, list[str]]],
    agents: dict[str, Any],
    device: str = "mps",
) -> tuple[dict[str, Any], dict[str, Tensor]]:
    from ..v7.engine import digest

    eng = DiagnoseEngine(c, device, verify_permutation=True)
    tree = Branches(eng)
    anchor_digest = digest(tree.states[()][0])
    tensors: dict[str, Tensor] = {}
    counter: dict[str, int] = {}

    def observe_fn(code: str, h: History, event: str) -> list[float]:
        z, _, pre, post = tree.node(h, event)
        idx = counter.setdefault(code, len(counter))
        for tag_name, snap in (("pre", pre), ("post", post)):
            w_dict, opt_dict = snap[0], snap[1]
            m1, m2 = extract_moments(eng.net, opt_dict)
            for p_name, val in w_dict.items():
                tensors[f"n{idx}.{tag_name}.w.{p_name}"] = val.clone().contiguous()
            for p_name, val in m1.items():
                tensors[f"n{idx}.{tag_name}.m1.{p_name}"] = val.clone().contiguous()
            for p_name, val in m2.items():
                tensors[f"n{idx}.{tag_name}.m2.{p_name}"] = val.clone().contiguous()
        return z

    def finish_fn(end_idx: int, h: History, retained: int) -> None:
        w_dict, steps = tree.finish(h)
        require(steps == retained, "Retained step count mismatch")
        for p_name, val in w_dict.items():
            tensors[f"e{end_idx}.{p_name}"] = val.clone().contiguous()

    record = play(c, plans, agents, observe_fn, finish_fn)
    return {"case": c, "anchor": anchor_digest, "record": record}, tensors


def replay(obj: dict[str, Any], plans: tuple[int, dict[str, list[str]]], agents: dict[str, Any]) -> None:
    trace = obj["record"]
    replayed = play(
        obj["case"],
        plans,
        agents,
        lambda code, _h, _e: trace["signals"][code],
        lambda _i, _h, _r: None,
    )
    require(replayed == trace, "Deterministic decision replay drift")
