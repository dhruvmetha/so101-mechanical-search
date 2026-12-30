"""One-sweep proposal families for the clean SO101 shelf comparison.

``generate`` deliberately produces proposals rather than plans: the runner executes at
most one returned :class:`common.imm4m.Step`.  A caller advances an iterator only after
that attempt was unsuccessful and has restored the known pose.  Thus the I-M4M iterator
does no CBS work until it is first advanced, and makes exactly one penalised replan after
its initial candidates have all failed.

The paper-style control uses actual deaths above the full-gripper threshold.
Sahal's fallback and nearest controls use the jaw-tip threshold and clipped intervals.
The combined planner tries group CBS first and then PHIS with fallback.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

from shelf_search.proposals import ph_groups
from shelf_search.robots.so101.runtime.common import (
    group_cbs,
    imm4m,
    ngr,
    ph_planner,
    ph_sweep,
    retrieval_check,
)
from shelf_search.robots.so101.runtime.common.imm4m import Step


METHODS = ("im4m", "phis_paper", "phis_fallback", "group_cbs", "combined", "nearest")


def _from_root(env, make: Callable[[], list[Step]]) -> tuple[Step, ...]:
    """Collect geometry/CBS proposals without leaving a changed shelf snapshot."""
    root = retrieval_check.snapshot(env)
    try:
        return tuple(make())
    finally:
        retrieval_check.restore(env, root)


def _imm4m(env) -> Iterator[Step]:
    """Initial I-M4M root candidates, then one failed-goal replan when advanced."""
    result = imm4m.Result()
    failed_goals: dict[str, list[tuple[float, float]]] = {}
    seen = set()
    for _ in range(2):
        root = retrieval_check.snapshot(env)
        try:
            candidates = imm4m._candidates(env, failed_goals, result)
        finally:
            retrieval_check.restore(env, root)
        if not candidates:
            return
        for step in candidates:
            # CBS can express the same physical stroke through more than one path.
            # A one-sweep comparison should not spend a retry on that duplicate.
            key = imm4m._key(step)
            if key in seen:
                continue
            seen.add(key)
            # This executes only when the caller asks for the following candidate.
            # That is precisely the signal that this proposal did not succeed.
            yield step
            failed_goals.setdefault(step.cylinder, []).append(step.goal_xy)


def _paper_candidates(env, h: float) -> list[Step]:
    """Algorithm-5-style PH proposals at actual (unclipped) deaths above ``h``.

    Sahal's ``persistent_radii(points, h)`` clips an interval at h.  This control
    instead retains only persistent intervals that *begin* at an observed death above
    h.  If there is no such death, the paper's grouping is made deterministic: one
    blocker remains a singleton; otherwise all blockers are the one component formed
    by the below-width deaths.
    """
    corridor = ngr.retrieval_corridor(env)
    if corridor is None:
        return []
    names = ngr.blockers(env, corridor)
    if not names:
        return []
    points = ph_planner._points(env, names)
    radii = [r for r in ph_groups.persistent_radii(points) if r.radius_m > h]
    if not radii:
        deaths = ph_groups.merge_radii(points)
        radius = (
            ph_groups.singletons(points)
            if len(names) == 1
            else ph_groups.PersistentRadius(max(deaths), float("inf"), 1)
        )
        radii = [radius]
    steps, seen = [], set()
    for radius in radii:
        groups = [
            [names[i] for i in group]
            for group in ph_groups.groups_at(points, radius.radius_m)
        ]
        group = ph_sweep.closest_group(env, corridor, groups)
        side = ph_sweep.preferred_side(env, corridor, group)
        if (tuple(group), side) in seen:
            continue
        seen.add((tuple(group), side))
        sweep = ph_sweep.box_sweep(env, corridor, group, side)
        if sweep.dropped is None:
            steps.append(
                ph_planner.GroupStep(
                    " ".join(group),
                    sweep.start_xy,
                    sweep.end_xy,
                    sweep.end_xy,
                    1,
                    radius.radius_m,
                    radius.n_groups,
                    len(names),
                    sweep.robot_time_s,
                    side,
                    False,
                )
            )
    return steps


def generate(env) -> dict[str, Iterator[Step]]:
    """Return the six deterministic, one-sweep candidate streams at ``env``'s pose.

    Non-I-M4M streams are materialised once so comparisons share their candidate list
    and each stream is safe to consume after the runner restores its known snapshot.
    """
    paper_h = ph_sweep.min_radius_m(env, "gripper")
    h = ph_sweep.min_radius_m(env, "jaw tips")
    paper = _from_root(env, lambda: _paper_candidates(env, paper_h))
    fallback = _from_root(
        env, lambda: ph_planner.candidates(env, h, imm4m.Result(), fallback=True)[0]
    )
    cbs = _from_root(env, lambda: group_cbs.candidates(env, imm4m.Result()))
    nearest = _from_root(
        env,
        lambda: ph_planner.candidates(
            env, h, imm4m.Result(), fallback=True, grouping=False
        )[0],
    )
    return {
        "im4m": _imm4m(env),
        "phis_paper": iter(paper),
        "phis_fallback": iter(fallback),
        "group_cbs": iter(cbs),
        "combined": iter((*cbs, *fallback)),
        "nearest": iter(nearest),
    }
