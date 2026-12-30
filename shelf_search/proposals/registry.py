"""Policy registry for the Study 33 family, historical controls and beam."""

import random
from dataclasses import dataclass, replace

import numpy as np

from .cem import CEM

FIXED = ("uniform", "cylinder", "blocker")
DETERMINISTIC = (
    "phis_native",
    "phis_fallback",
    "group_cbs",
    "im4m",
    "nearest",
    "phis_paper",
)
ADAPTIVE = ("cem", "permuted", "cem_batch", "permuted_batch")
AWARE = ("single", "single_target", "rerank", "aware", "aware192")
PREDICTORS = ("predict", "chain", "access", "sinks", "sinks_geo")
RANKED = tuple(
    f"{mode}{size}"
    for size in (64, 192)
    for mode in ("geometry", "random", "diverse", "feedback")
)
EXPLORATORY = (
    "mixed",
    "ranked",
    "ranked_free",
    "hybrid_ranked",
    "hybrid_mixed",
    "hybrid_free",
    "hybrid_ranked_free",
    "phis_ranked",
    "phis_free",
    "phis_cbs",
)
POLICIES = (
    *FIXED,
    *DETERMINISTIC,
    *ADAPTIVE,
    *AWARE,
    *RANKED,
    "extended",
    "hybrid",
    "combined",
    "beam",
    *(p + "192" for p in PREDICTORS),
    *("extended_" + p for p in PREDICTORS),
    *EXPLORATORY,
    "heuristic",
    "random",
    "phia_first",
    "phia_checked",
)


@dataclass(frozen=True)
class Config:
    policy: str
    slot: int
    seed: int = 2311
    budget: int = 32
    depth: int = 1
    width: int = 3
    traversal: str = "beam"


def draw(node, cfg, label, i, opt=None):
    family = (*FIXED, "cem").index(label)
    rng = np.random.default_rng([cfg.seed, cfg.slot, family, i])
    return node.sample(label, rng, opt)


def rewards(batch, slot, g, permuted):
    # Study 23 objective. Rejections stay masked even in the permuted control.
    def score(a):
        if not a["cost"]:
            return -5.0
        if not a["stroke_complete"]:
            return -1.0
        c = a.get("clearance_m")
        return (
            int(a["stroke_hit"])
            - int(a["entry_hit"])
            - int(a["exit_hit"])
            - int(a["sweep_arm_red"])
            + (0.4 * np.tanh(c / 0.02) if c is not None else -0.45)
        )

    values = np.array([score(a) for a in batch])
    if permuted:
        active = np.array([bool(a["cost"]) for a in batch])
        values[active] = np.random.default_rng([2340, slot, g]).permutation(
            values[active]
        )
    return values


def adaptive(node, cfg, left):
    optimizer = CEM(node.floor, None)
    full = cfg.policy.endswith("_batch")
    for g in range(8):
        if full and left() < 8:
            return
        batch = []
        for j in range(8):
            step = draw(
                node,
                cfg,
                "cem" if g else "blocker",
                8 * g + j,
                optimizer if g else None,
            )
            batch.append((yield "cem" if g else "blocker", step, full and j < 7))
        scores = rewards(batch, cfg.slot, g, cfg.policy.startswith("permuted"))
        node.metrics.setdefault("updates", []).append(optimizer.update(batch, scores))


def bank(node, cfg, size, shuffle=2399):
    batch = getattr(node, "sample_bank", None)
    if batch is not None:
        pool = batch(cfg, size)
    elif size == 64:
        pool = [draw(node, cfg, FIXED[i % 3], i // 3) for i in range(64)]
    else:
        pool = [draw(node, cfg, f, i) for f in FIXED for i in range(64)]
    random.Random(shuffle + cfg.slot).shuffle(pool)
    return pool


def key(step):
    return tuple(round(float(x), 5) for x in (*step.start_xy, *step.end_xy))


def policy(node, cfg, left):
    name = cfg.policy
    if name not in POLICIES:
        raise ValueError(name)
    if name in ("random", "heuristic"):
        yield from first_executable(node, cfg)
        return
    if name in ("phia_checked", "phia_first"):
        for step in node.generate("phis_native"):
            outcome = yield name, step, False
            if name == "phia_first" or outcome["successor"]:
                break
        return
    if name in ADAPTIVE:
        yield from adaptive(node, cfg, left)
        return
    if name in FIXED:
        for i in range(64):
            yield name, draw(node, cfg, name, i), False
        return
    if name in DETERMINISTIC:
        for step in node.generate(name):
            yield name, step, False
        return
    if name in EXPLORATORY:
        if name.startswith("hybrid"):
            yield from policy(node, replace(cfg, policy="hybrid"), left)
        elif name.startswith("phis"):
            yield from policy(node, replace(cfg, policy="phis_fallback"), left)
        if name == "phis_cbs":
            yield from policy(node, replace(cfg, policy="group_cbs"), left)
            return
        pool = (
            [draw(node, cfg, "uniform", i) for i in range(64)]
            if name.endswith("free")
            else bank(node, cfg, 64, 2199)
        )
        order = (
            node.order("geometry", pool, []) if "ranked" in name else range(len(pool))
        )
        for i in order:
            yield name, pool[i], False
        return
    paths = []
    if name in AWARE:
        paths = [
            p
            for p in node.dependencies()
            if p["status"] == "ok"
            and (not name.startswith("single") or p["name"] == "original")
        ]
    if name in (
        "beam",
        "combined",
        "hybrid",
        "single",
        "single_target",
        "rerank",
        "aware",
    ) or name.startswith("extended"):
        sources = ["phis_fallback", "group_cbs"]
        if name == "combined":
            sources.reverse()
        first = [(f, s) for f in sources for s in node.generate(f)]
        seen = set()
        prior = []
        if paths and name in ("single_target", "aware"):
            seen = {key(s) for _, s in first}
            sets = sorted(
                {
                    tuple(
                        sorted(p["blockers"], key=lambda k: (node.positions[k][0], k))
                    )
                    for p in paths
                    if p["blockers"]
                }
            )
            for group in sets:
                for s in node.wall(group, []):
                    if key(s) not in seen:
                        seen.add(key(s))
                        first.append(("target", s))
        order = (
            node.order("aware", [s for _, s in first], paths)
            if paths
            else range(len(first))
        )
        for i in order:
            source, step = first[i]
            if name == "beam":
                endpoints = tuple(step.start_xy) + tuple(step.end_xy)
                if endpoints in seen:
                    continue
                seen.add(endpoints)
            outcome = yield source, step, False
            if source != "target":
                prior.append(outcome)
        if name in ("beam", "combined"):
            return
        wall = [s for s in node.wall(node.blockers, prior) if key(s) not in seen]
        for i in node.order("aware", wall, paths) if paths else range(len(wall)):
            yield "wall", wall[i], False
        if name == "hybrid":
            return
    size = 64 if name.endswith("64") else 192
    pool = bank(node, cfg, size)
    mode = name.removeprefix("extended_").removesuffix(str(size))
    if name == "extended" or name in AWARE:
        mode = "aware" if paths else "geometry"
    if mode in ("diverse", "feedback"):
        stream = node.feedback(pool, mode)
        feedback = None
        for _ in range(64):
            outcome = yield mode, pool[stream.send(feedback)], False
            feedback = outcome if outcome["cost"] and mode == "feedback" else None
        return
    order = list(range(size)) if mode == "random" else node.order(mode, pool, paths)
    if sorted(order) != list(range(size)):
        raise ValueError("invalid bank permutation")
    for i in order[:64]:
        yield mode, pool[i], False


def first_executable(node, cfg):
    """Early Sahal first-stroke baselines with the current evaluator and call unit."""
    rng = np.random.default_rng([cfg.seed, 2, cfg.slot, int(cfg.policy == "heuristic")])
    for step in node.historical(cfg.policy, rng):
        outcome = yield cfg.policy, step, False
        if outcome["cost"]:
            return
