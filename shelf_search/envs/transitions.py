"""Shared transition operations for the native planners, with process-local environments."""

import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter as clock

from ..planners.phim import Push
from ..actions import Action
from ..actions import Edge


from ..proposals import ph_groups as ph


def points(n):
    return [n.positions[g] for g in n.blockers]


def counts(n, r):
    return len(n.blockers), len(ph.groups_at(points(n), r))


def proposals(branch):
    n = branch.node
    if not n.blockers:
        return []
    with branch.geometry() as geometry:
        env, corr, box = geometry.env, geometry.corridor, geometry.box
        h = box.min_radius_m(env, "gripper")
        pts = points(n)
        # Actual persistent deaths as in the paper control. Last merge below h
        # means the same single component at h. Use h for that reward query.
        radii = [p.radius_m for p in ph.persistent_radii(pts) if p.radius_m >= h] or [h]
        actions = []
        for r in radii:
            groups = [[n.blockers[i] for i in ids] for ids in ph.groups_at(pts, r)]
            group = box.closest_group(env, corr, groups)
            for side in ("left", "right"):
                sweep = box.box_sweep(env, corr, group, side)
                step = (
                    None
                    if sweep.dropped
                    else Action(
                        " ".join(group), tuple(sweep.start_xy), tuple(sweep.end_xy)
                    )
                )
                actions.append(Push(step, r, side, sweep.dropped))
        return actions


def attempt(problem, state, push):
    """Delegate to Branch.attempt and observe the real post-stroke configuration,
    including terminal goals for which the public API hides successor handles."""
    if push.dropped:
        return Edge(0, "proposal", info=dict(steps=0, reason=push.dropped))
    began = clock()
    branch = problem.node(state)
    branch.node.capture_terminal = push.radius is not None
    edge = branch.attempt(push.step)
    if edge.goal and push.radius is not None:
        edge.info["terminal_counts"] = counts(
            problem.backend.node(branch.node.post_stroke), push.radius
        )
    edge.info.update(attempt_s=clock() - began, pid=os.getpid())
    return edge


def _init(problem):
    global _local
    _local = problem


def _task(item):
    raw, push = item
    _local.reset()
    state = _local.root if raw is None else _local._save(raw)
    edge = attempt(_local, state, push)
    if edge.successor is not None:
        edge.successor = _local._read(edge.successor)[0]
    return edge


class Executor:
    def __init__(self, problem, arm, width):
        self.problem, self.arm = problem, arm
        self.pool = None
        if arm == "parallel" and width > 1:
            # The scoped shelf hooks require process isolation. A process
            # that initialized the Warp device must not fork a CPU pool.
            if "warp42.device" in sys.modules:
                raise RuntimeError("start a fresh CPU process after MJX-Warp")
            self.pool = ProcessPoolExecutor(
                width - 1,
                mp_context=mp.get_context("fork"),
                initializer=_init,
                initargs=(problem,),
            )
        elif arm not in ("serial", "control", "parallel"):
            raise ValueError(arm)

    def close(self):
        if self.pool:
            self.pool.shutdown()

    def run(self, pairs):
        p = self.problem
        if self.pool:
            # At most width-1 subprocesses. The caller handles one candidate,
            # including the whole wave if only one passed proposal geometry.
            # A fork inherits its own immutable root. Avoid pickling MjData
            # and the model on that common path. Commit in incoming order.
            live = [i for i, (_, a) in enumerate(pairs) if not a.dropped]
            tasks = {}
            for i in live[:-1]:
                state, push = pairs[i]
                raw = p._read(state)[0]
                tasks[i] = self.pool.submit(
                    _task, (None if state == p.root else raw, push)
                )
            edges = [
                None if i in tasks else attempt(p, *pair)
                for i, pair in enumerate(pairs)
            ]
            for i, task in tasks.items():
                edge = task.result()
                if edge.successor is not None:
                    edge.successor = p._save(edge.successor)
                edges[i] = edge
            return edges, {}
        return [attempt(p, *pair) for pair in pairs], {}
