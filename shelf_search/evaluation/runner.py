"""Search against known geometry, freeze one plan and validate it exactly once."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import random
import hashlib
import numpy as np

from ..proposals.registry import Config, POLICIES
from ..actions import DirectPlan, stroke_count
from ..search import tree
from ..planners import native


@contextmanager
def _seeded(seed):
    py, npy = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npy)


def run(
    problem,
    method,
    *,
    budget=32,
    depth=1,
    width=None,
    traversal=None,
    controlled=False,
    arm="serial",
    timeout=None,
    archive=None,
):
    """The same call budget and validation boundary apply to every planner."""
    standalone = method in ("phim", "i_m4m")
    if width is None:
        width = 1 if standalone else 3
    if traversal is None:
        traversal = "native" if standalone else "beam"
    if any(type(x) is not int or x < 1 for x in (budget, depth, width)):
        raise ValueError("invalid search limits")
    if standalone:
        if controlled or traversal != "native":
            raise ValueError("native planners select their own traversal")
    elif (
        method not in POLICIES
        or traversal not in ("beam", "bfs", "dfs", "uct")
        or arm != "serial"
        or timeout is not None
    ):
        raise ValueError("invalid generator or traversal configuration")
    if archive is not None and Path(archive).exists():
        raise FileExistsError(archive)
    with _seeded(problem.seed):
        start = perf_counter()
        if standalone:
            r, plan = native.solve(
                problem,
                method,
                arm=arm,
                width=width,
                budget=budget,
                depth=depth,
                timeout=timeout,
            )
        else:
            cfg = Config(
                method,
                problem.meta["slot"],
                problem.seed,
                budget,
                depth,
                width,
                traversal,
            )
            r, plan = tree.solve(problem, cfg, controlled)
        before = perf_counter()
        attempts = r["attempts"]
        if (
            r["calls"] != sum(x[2] for x in attempts)
            or r["calls"] > budget
            or stroke_count(plan) > depth
            or (isinstance(plan, DirectPlan) and attempts)
        ):
            raise RuntimeError("inconsistent search ledger")
        r.update(
            problem.meta,
            method=method,
            arm=arm,
            width=width,
            budget=budget,
            max_depth=depth,
            seed=problem.seed,
            traversal=traversal,
            controlled=controlled,
            steps=sum(x[4].get("steps", 0) for x in attempts),
            depth=stroke_count(plan),
            ok=False,
            replays=0,
            search_seconds=before - start,
        )
        if "retrieval" in problem.meta:
            r.update(
                direct=isinstance(plan, DirectPlan),
                retrieval_seconds=r.get("root_retrieval", {}).get("seconds", 0.0)
                + sum(
                    x[4].get("retrieval_plan", {}).get("seconds", 0.0) for x in attempts
                ),
            )
        if plan is not None:
            with TemporaryDirectory() as folder:
                path = Path(archive) if archive else Path(folder) / "plan.npz"
                replay = problem.replay(plan, path)
                r.update(
                    replays=1,
                    replay=replay,
                    ok=replay["ok"],
                    archive_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
        end = perf_counter()
        r.update(
            replay_seconds=end - before if plan is not None else 0.0,
            seconds=end - start,
        )
        return r
