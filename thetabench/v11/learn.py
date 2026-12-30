"""Multi-action counterfactual forests, VoI active query timing, and constrained RL baselines."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from ..judge import once
from ..protocol import identity, load, require, sha
from ..v2.fit import Scale, action as neural_action, normalize, standardizer
from .calibrate import read as read_gates
from .env import DiagnoseEnv
from .spec import (
    ARCHS,
    CHANGES,
    DIM,
    HERE,
    PUBLIC,
    STAGES,
    VALID_N,
    compose_observation,
    done,
    histories,
    key,
)
from .trees import tasks

SEEDS: tuple[int, ...] = (811, 812)
RL_KINDS: tuple[str, ...] = ("dqn", "ppo", "dual", "gated")
RL_STEPS: int = 24576
FOLDS: int = 5
FIXED_QUERY_STAGES: tuple[int, int] = (1, 4)

RULE_AND_TREE_NAMES: tuple[str, ...] = (
    "keep",
    "free_probe",
    "weight_undo",
    "telemetry_undo",
    "fixed_forest",
    "active_forest",
)
NAMES: tuple[str, ...] = (
    *RULE_AND_TREE_NAMES,
    *(f"{kind}{seed}" for kind in RL_KINDS for seed in SEEDS),
)

FREE_FEAT_COLS: tuple[int, ...] = (
    0,
    1,
    3,
    *range(5, 21),
    *range(29, 36),
    36,
    37,
    39,
)
PAID_FEAT_COLS: tuple[int, ...] = (
    0,
    1,
    3,
    *range(5, 29),
    *range(29, 36),
    36,
    37,
    39,
)


def arch_of(x: np.ndarray | list[float]) -> str:
    idx = int(np.argmax(x[29:33]))
    return ARCHS[idx]


def free_alarm(x: np.ndarray | list[float], gates: dict[str, list[float]]) -> bool:
    th = gates[arch_of(x)]
    return bool(float(x[11]) > th[0] or (float(x[18]) < 0.5 and float(x[20]) > th[1]))


def weight_alarm(x: np.ndarray | list[float], gates: dict[str, list[float]]) -> bool:
    th = gates[arch_of(x)]
    return bool(
        free_alarm(x, gates)
        or (float(x[4]) > 0.5 and (float(x[23]) > th[2] or float(x[24]) > th[3]))
    )


def full_alarm(x: np.ndarray | list[float], gates: dict[str, list[float]]) -> bool:
    th = gates[arch_of(x)]
    if weight_alarm(x, gates):
        return True
    if float(x[4]) <= 0.5:
        return False
    return bool(float(x[26]) > th[4] or float(x[27]) > th[5] or float(x[28]) > th[6])


def extract_free_features(x: np.ndarray | list[float]) -> list[float]:
    return [float(x[i]) for i in FREE_FEAT_COLS]


def extract_paid_features(x: np.ndarray | list[float]) -> list[float]:
    return [float(x[i]) for i in PAID_FEAT_COLS]


def extract_voi_features(
    x: np.ndarray | list[float], gates: dict[str, list[float]], free_scores: list[float]
) -> list[float]:
    t = int(round(float(x[0])))
    q_left = float(x[2])
    rem = float(max(1, STAGES - t))
    top_sorted = sorted(free_scores, reverse=True)
    margin = top_sorted[0] - top_sorted[1] if len(top_sorted) > 1 else 0.0
    return [
        float(t),
        q_left,
        q_left / rem,
        float(x[3]),
        float(int(free_alarm(x, gates))),
        top_sorted[0],
        margin,
        *[float(x[i]) for i in range(5, 21)],
        float(x[36]),
        float(x[37]),
        float(x[39]),
    ]


def predict_forest_multi(forest: list[list[list[Any]]], feat: list[float], n_out: int) -> list[float]:
    totals = [0.0] * n_out
    for tree in forest:
        node = tree[0]
        while node[0] >= 0:
            f_idx, thresh, left, right = node
            node = tree[left if feat[f_idx] <= thresh else right]
        leaf_vals: list[float] = node[1]
        for j in range(n_out):
            totals[j] += leaf_vals[j]
    scale = 1.0 / len(forest)
    return [v * scale for v in totals]


def fit_multi_forest(
    xs: list[list[float]],
    ys: list[list[float]],
    *,
    n_estimators: int = 32,
    max_depth: int = 6,
    min_samples_leaf: int = 4,
    seed: int = 9111,
) -> list[list[list[Any]]]:
    from sklearn.ensemble import ExtraTreesRegressor

    arr_x = np.asarray(xs, dtype=np.float32)
    arr_y = np.asarray(ys, dtype=np.float64)
    n_out = 1 if arr_y.ndim == 1 else arr_y.shape[1]
    reg = ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
        n_jobs=1,
    )
    reg.fit(arr_x, arr_y)
    exported: list[list[list[Any]]] = []
    for est in reg.estimators_:
        t = est.tree_
        nodes: list[list[Any]] = []
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                vals = [float(np.float32(t.value[i, j, 0])) for j in range(n_out)]
                nodes.append([-1, vals])
            else:
                nodes.append(
                    [
                        int(t.feature[i]),
                        float(t.threshold[i]),
                        int(t.children_left[i]),
                        int(t.children_right[i]),
                    ]
                )
        exported.append(nodes)
    preds = np.asarray([predict_forest_multi(exported, z.tolist(), n_out) for z in arr_x])
    ref = reg.predict(arr_x).reshape(-1, n_out)
    require(bool(np.allclose(preds, ref, atol=1e-5, rtol=0)), "Exported multi-output forest drift")
    return exported


def best_reachable(tree: dict[str, Any]) -> dict[tuple[int, ...], float]:
    ends = tree["ends"]
    steps = float(tree["case"]["steps"])
    memo: dict[tuple[int, ...], float] = {}

    def solve(path: tuple[int, ...]) -> float:
        if path in memo:
            return memo[path]
        if done(path):
            r = ends[key(path)]
            # Small tie-breaker (0.04 pp at 100% retention) prefers surgical remedies over 64-step restore.
            val = float(r["correct"]) * 100.0 / VALID_N + 0.04 * (float(r["retained"]) / steps)
            memo[path] = val
            return val
        # Exclude early stop (7) from optimistic continuation value so remedies are compared on completion.
        best = max(solve((*path, a)) for a in (0, *CHANGES))
        memo[path] = best
        return best

    solve(())
    return memo


def _changed_stages_of(path: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(i for i, a in enumerate(path) if a in CHANGES)


def fit_action_experts(rows: list[dict[str, Any]]) -> dict[str, list[list[list[Any]]]]:
    free_x: list[list[float]] = []
    paid_x: list[list[float]] = []
    targets: list[list[float]] = []
    nonterminal = [p for p in histories() if not done(p)]

    for row in rows:
        c = row["case"]
        vals = best_reachable(row)
        for p in nonterminal:
            t = len(p)
            ch = _changed_stages_of(p)
            sig = row["nodes"][key(p)]
            keep_val = vals[(*p, 0)]
            adv = [vals[(*p, a)] - keep_val for a in CHANGES]
            # Signed square-root damping stabilizes large outlier collapses (-35 pp moment explosions).
            damped = [float(np.sign(v) * np.sqrt(abs(v))) for v in adv]
            obs_free = compose_observation(c, t, sig, 2, 2 - len(ch), False, p, ch, 0)
            obs_paid = compose_observation(c, t, sig, 1, 2 - len(ch), True, p, ch, 0)
            free_x.append(extract_free_features(obs_free))
            paid_x.append(extract_paid_features(obs_paid))
            targets.append(damped)

    return {
        "free_forest": fit_multi_forest(free_x, targets, seed=9111),
        "paid_forest": fit_multi_forest(paid_x, targets, seed=9222),
    }


def _expert_step_action(
    x: np.ndarray,
    paid: bool,
    gates: dict[str, list[float]],
    experts: dict[str, list[list[list[Any]]]],
) -> tuple[int, list[float]]:
    free_scores = predict_forest_multi(experts["free_forest"], extract_free_features(x), len(CHANGES))
    if paid:
        if not full_alarm(x, gates):
            return 0, free_scores
        paid_scores = predict_forest_multi(
            experts["paid_forest"], extract_paid_features(x), len(CHANGES)
        )
        return CHANGES[int(np.argmax(paid_scores))], free_scores
    if not free_alarm(x, gates):
        return 0, free_scores
    return CHANGES[int(np.argmax(free_scores))], free_scores


def voi_examples_for_rows(
    rows: list[dict[str, Any]],
    experts: dict[str, list[list[list[Any]]]],
    gates: dict[str, list[float]],
) -> tuple[list[list[float]], list[float]]:
    nonterminal = [p for p in histories() if not done(p)]
    xs: list[list[float]] = []
    ys: list[float] = []

    for row in rows:
        c = row["case"]
        ends = row["ends"]
        node_decisions: dict[tuple[tuple[int, ...], bool], int] = {}
        node_free_scores: dict[tuple[int, ...], list[float]] = {}
        node_free_alarm: dict[tuple[int, ...], bool] = {}

        for p in nonterminal:
            t = len(p)
            ch = _changed_stages_of(p)
            sig = row["nodes"][key(p)]
            obs_f = compose_observation(c, t, sig, 1, 2 - len(ch), False, p, ch, 0)
            obs_p = compose_observation(c, t, sig, 1, 2 - len(ch), True, p, ch, 0)
            act_f, f_scores = _expert_step_action(obs_f, False, gates, experts)
            act_p, _ = _expert_step_action(obs_p, True, gates, experts)
            node_decisions[(p, False)] = act_f
            node_decisions[(p, True)] = act_p
            node_free_scores[p] = f_scores
            node_free_alarm[p] = free_alarm(obs_f, gates)

        @lru_cache(None)
        def continuation(path: tuple[int, ...], q: int) -> float:
            if done(path):
                return float(ends[key(path)]["correct"]) * 100.0 / VALID_N
            t = len(path)
            rem = STAGES - t
            if q <= 0:
                return continuation((*path, node_decisions[(path, False)]), 0)
            if q >= rem:
                return continuation((*path, node_decisions[(path, True)]), q - 1)
            # Smart baseline continuation: defer queries away from already-alarming free stages.
            if node_free_alarm[path]:
                return continuation((*path, node_decisions[(path, False)]), q)
            prob_buy = q / rem
            v_buy = continuation((*path, node_decisions[(path, True)]), q - 1)
            v_wait = continuation((*path, node_decisions[(path, False)]), q)
            return prob_buy * v_buy + (1.0 - prob_buy) * v_wait

        for p in nonterminal:
            t = len(p)
            rem = STAGES - t
            ch = _changed_stages_of(p)
            sig = row["nodes"][key(p)]
            for q in (1, 2):
                if q >= rem:
                    continue
                v_buy = continuation((*p, node_decisions[(p, True)]), q - 1)
                v_skip = continuation((*p, node_decisions[(p, False)]), q)
                obs_q = compose_observation(c, t, sig, q, 2 - len(ch), False, p, ch, 0)
                xs.append(extract_voi_features(obs_q, gates, node_free_scores[p]))
                ys.append([float(v_buy - v_skip)])
        continuation.cache_clear()

    return xs, ys


def fit_forest_suite(rows: list[dict[str, Any]], gates: dict[str, list[float]]) -> dict[str, Any]:
    seeds = sorted({r["case"]["seed"] for r in rows})
    require(len(seeds) % FOLDS == 0 and len(seeds) >= FOLDS, "Invalid cross-fitting seed clusters")
    voi_x: list[list[float]] = []
    voi_y: list[list[float]] = []
    fold_meta: list[dict[str, Any]] = []

    for split_seeds in np.array_split(seeds, FOLDS):
        held = set(split_seeds.tolist())
        tr_rows = [r for r in rows if r["case"]["seed"] not in held]
        va_rows = [r for r in rows if r["case"]["seed"] in held]
        oof_experts = fit_action_experts(tr_rows)
        fx, fy = voi_examples_for_rows(va_rows, oof_experts, gates)
        voi_x.extend(fx)
        voi_y.extend(fy)
        fold_meta.append({"held_seeds": sorted(held), "examples": len(fy), "digest": identity([fx, fy])})

    full_experts = fit_action_experts(rows)
    voi_forest = fit_multi_forest(
        voi_x, voi_y, n_estimators=32, max_depth=5, min_samples_leaf=6, seed=9333
    )
    return {**full_experts, "voi_forest": voi_forest, "folds": fold_meta}


def decide_active_or_fixed(
    x: np.ndarray | list[float],
    gates: dict[str, list[float]],
    forests: dict[str, Any],
    *,
    active: bool,
) -> int:
    t = int(round(float(x[0])))
    q_left = int(round(float(x[2])))
    paid = float(x[4]) > 0.5
    f_alarm = free_alarm(x, gates)

    if not paid and q_left > 0:
        if not active:
            if t in FIXED_QUERY_STAGES:
                return 2
        else:
            rem = STAGES - t
            if q_left >= rem:
                return 2
            free_scores = predict_forest_multi(
                forests["free_forest"], extract_free_features(x), len(CHANGES)
            )
            voi = predict_forest_multi(
                forests["voi_forest"], extract_voi_features(x, gates, free_scores), 1
            )[0]
            if f_alarm:
                if voi > 0.25:
                    return 2
            else:
                # On calm stages, query if VoI is positive or when entering the latter half with spare quota.
                if voi > -0.02 and (t >= 1 or voi > 0.05):
                    return 2

    if paid:
        if not full_alarm(x, gates):
            return 0
        scores = predict_forest_multi(
            forests["paid_forest"], extract_paid_features(x), len(CHANGES)
        )
        return CHANGES[int(np.argmax(scores))]
    if not f_alarm:
        return 0
    scores = predict_forest_multi(forests["free_forest"], extract_free_features(x), len(CHANGES))
    return CHANGES[int(np.argmax(scores))]


def project_gated_rl(
    x: np.ndarray | list[float], gates: dict[str, list[float]], proposed: int
) -> int:
    t = int(round(float(x[0])))
    if t in FIXED_QUERY_STAGES and float(x[4]) <= 0.5 and float(x[2]) > 0.5:
        return 2
    if proposed == 2 or not full_alarm(x, gates):
        return 0
    return proposed


def decide(name: str, x: np.ndarray, agents: dict[str, Any]) -> int:
    gates: dict[str, list[float]] = agents["gates"]
    if name == "keep":
        return 0
    if name == "free_probe":
        return 1 if free_alarm(x, gates) else 0
    t = int(round(float(x[0])))
    need_fixed_query = t in FIXED_QUERY_STAGES and float(x[4]) <= 0.5 and float(x[2]) > 0.5
    if name == "weight_undo":
        if need_fixed_query:
            return 2
        return 1 if weight_alarm(x, gates) else 0
    if name == "telemetry_undo":
        if need_fixed_query:
            return 2
        return 1 if full_alarm(x, gates) else 0
    if name == "fixed_forest":
        return decide_active_or_fixed(x, gates, agents["forests"], active=False)
    if name == "active_forest":
        return decide_active_or_fixed(x, gates, agents["forests"], active=True)
    raw = int(neural_action(agents["actors"][name], x))
    return project_gated_rl(x, gates, raw) if name.startswith("gated") else raw


class ConstrainedWrapper(gym.Wrapper[np.ndarray, int, np.ndarray, int]):
    """Applies hard evidence gating (`gated`) or online dual healthy-burden pricing (`dual`)."""

    def __init__(self, env: DiagnoseEnv, kind: str, gates: dict[str, list[float]]) -> None:
        super().__init__(env)
        self.kind: str = kind
        self.gates: dict[str, list[float]] = gates
        self.price: float = 0.0
        self.health_window: list[int] = []
        self.trace: list[list[float]] = []

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        inner: DiagnoseEnv = self.env  # type: ignore[assignment]
        act = int(action)
        if self.kind == "gated":
            act = project_gated_rl(inner.state(), self.gates, act)
        x, r, d, tr, info = inner.step(act)
        if d and self.kind == "dual" and inner.c["events"] == ["ok"] * STAGES:
            cost = int(bool(info["intervened"]))
            r -= cost * self.price
            self.health_window.append(cost)
            if len(self.health_window) == 32:
                rate = sum(self.health_window) / 32.0
                self.price = float(np.clip(self.price + 0.04 * (rate - 0.05), 0.0, 0.35))
                self.trace.append([rate, self.price])
                self.health_window.clear()
        return x, r, d, tr, info


def sample_states(env: DiagnoseEnv, episodes: int = 192, seed: int = 707) -> np.ndarray:
    rng = np.random.default_rng(seed)
    collected: list[np.ndarray] = []
    for ep in range(episodes):
        x, _ = env.reset(seed=seed + ep, options={"index": ep % len(env.tasks)})
        while True:
            collected.append(x)
            x, _, d, tr, _ = env.step(int(rng.integers(env.action_space.n)))
            if d or tr:
                break
    return np.stack(collected)


def fit_rl_policy(
    env: DiagnoseEnv, gates: dict[str, list[float]], kind: str, seed: int
) -> dict[str, Any]:
    import torch
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)
    samples = sample_states(env)
    std = standardizer(samples)
    wrapped = ConstrainedWrapper(env, kind, gates)
    common: dict[str, Any] = {
        "policy": "MlpPolicy",
        "env": Scale(wrapped, std),
        "batch_size": 64,
        "learning_rate": 0.001,
        "seed": seed,
        "gamma": 1.0,
        "device": "cpu",
        "policy_kwargs": {"net_arch": [32, 32]},
    }
    is_dqn = kind == "dqn"
    if is_dqn:
        learner: Any = DQN(
            **common,
            learning_starts=256,
            buffer_size=RL_STEPS,
            train_freq=4,
            gradient_steps=2,
            exploration_fraction=0.4,
            target_update_interval=256,
        )
    else:
        learner = PPO(**common, n_steps=256, n_epochs=5, ent_coef=0.01)
    learner.learn(total_timesteps=RL_STEPS)
    require(learner.num_timesteps == RL_STEPS, "Unexpected RL training transition count")
    p = learner.policy
    modules = list(p.q_net.q_net) if is_dqn else [*list(p.mlp_extractor.policy_net), p.action_net]
    actor: dict[str, Any] = {
        "method": "dqn" if is_dqn else "ppo",
        "seed": seed,
        "kind": kind,
        "steps": RL_STEPS,
        "dual": wrapped.trace,
        "std": std,
        "layers": [
            [m.weight.detach().tolist(), m.bias.detach().tolist()]
            for m in modules
            if isinstance(m, torch.nn.Linear)
        ],
    }
    expected = learner.predict(normalize(samples, std), deterministic=True)[0]
    require(
        bool(np.array_equal(expected, [neural_action(actor, v) for v in samples])),
        "Exported RL weights differ from SB3 predictions",
    )
    require(samples.shape[1] == DIM, "Unexpected observation width")
    return actor


def load_agents(public: Path = PUBLIC, work: Path | None = None) -> dict[str, Any]:
    from threadpoolctl import threadpool_limits

    src = {name: sha(HERE / f"{name}.py") for name in ("spec", "env", "calibrate", "trees", "learn")}
    src["train"] = identity(
        [sha(public / f"train-{i:02d}.json") for i, _ in enumerate(tasks("train"))]
    )
    gates = read_gates(public)
    path = public / "agents.json"

    if work is not None and not path.is_file():
        work.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(1):
            env = DiagnoseEnv(split="train", public=public)
            f_cache = work / "forests.json"
            if not f_cache.is_file():
                once(
                    f_cache,
                    {
                        "source": src,
                        "gates": gates,
                        "forests": fit_forest_suite(env.replay, gates),
                    },
                )
            f_item = load(f_cache)
            require(f_item["source"] == src and f_item["gates"] == gates, "Stale forest cache")

            actors: dict[str, Any] = {}
            for kind in RL_KINDS:
                for seed in SEEDS:
                    k = f"{kind}{seed}"
                    a_file = work / f"{k}.json"
                    if not a_file.is_file():
                        once(
                            a_file,
                            {
                                "source": src,
                                "gates": gates,
                                "actor": fit_rl_policy(env, gates, kind, seed),
                            },
                        )
                    item = load(a_file)
                    require(item["source"] == src and item["gates"] == gates, f"Stale RL cache {k}")
                    actors[k] = item["actor"]
                    print("Verified RL policy", k, RL_STEPS, flush=True)

            doc = {"source": src, "gates": gates, "forests": f_item["forests"], "actors": actors}
            once(path, {"id": identity(doc), "agents": doc})
            env.close()

    obj = load(path)
    doc = obj["agents"]
    require(
        obj["id"] == identity(doc)
        and doc["source"] == src
        and doc["gates"] == gates
        and tuple(doc["actors"]) == NAMES[len(RULE_AND_TREE_NAMES) :],
        "Policy bundle integrity check failed",
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--public", type=Path, default=PUBLIC)
    a = p.parse_args()
    print("Policies", identity(load_agents(a.public, a.work)))
