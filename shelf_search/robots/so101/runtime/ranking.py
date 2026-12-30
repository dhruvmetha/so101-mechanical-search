"""Rank single strokes from initial grasp path geometry, without rollout feedback."""

from math import hypot
import numpy as np
from shelf_search.robots.so101.runtime.dependency import (
    BACK,
    FRONT,
    WALL,
    RADIUS,
    contact_graph,
)
from shelf_search.robots.so101.runtime.land_rank import score
from shelf_search.robots.so101.runtime import wall


def key(start, end):
    return tuple(round(float(x), 5) for x in (*start, *end))


def targeted(scene, pan, paths, prior):
    """Reuse the wall sampler per distinct dependency set, with no failed-trial hints."""
    positions = scene["positions"]
    sets = sorted(
        {
            tuple(sorted(p["blockers"], key=lambda n: (positions[n][0], n)))
            for p in paths
            if p["blockers"]
        }
    )
    seen = {key(*s) for s in prior}
    for group in sets:
        row = dict(
            positions=positions,
            blocker_names=group,
            methods={"phis_first": {"attempts": []}},
        )
        for step in wall.candidates(row, pan, allow_outward=True):
            k = key(step.start_xy, step.end_xy)
            if k not in seen:
                seen.add(k)
                yield step


def predict(positions, start, end):
    """The existing straight-line disc chain heuristic, including indirect motion."""
    edges, travel = contact_graph(positions, start, end)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = max(hypot(dx, dy), 1e-10)
    risk = int("cyl_red" in edges["jaw"]) + int(travel["cyl_red"] > 0)
    moved = {}
    for name, (x, y) in positions.items():
        if name == "cyl_red" or travel[name] <= 0:
            continue
        t = travel[name] / length
        x, y = x + t * dx, y + t * dy
        # Predicted boundary violations are ranking penalties only.
        risk += int(x < FRONT + RADIUS or x > BACK - RADIUS or abs(y) > WALL - RADIUS)
        moved[name] = (x, y)
    return moved, risk


def rank(scene, paths, proposals):
    """Sort by the easiest complete path, then the fraction opened and legacy score.

    Stationary grays retain exact trajectory contacts. For displaced grays test
    predicted centers against each path's low swept footprint. This also charges
    *new* obstructions. The prediction never replaces the post-stroke planner.
    """
    pos = scene["positions"]
    grays = sorted(set(pos) - {"cyl_red"})
    items = list(proposals)
    base = [score(pos, scene["blocker_names"], *proposals[k]) for k in items]
    if not paths:
        return sorted(items, key=dict(zip(items, base)).get, reverse=True)
    count = np.zeros((len(items), len(paths)), dtype=int)
    risks = []
    predicted = []
    for k in items:
        moved, risk = predict(pos, *proposals[k])
        predicted.append(moved)
        risks.append(risk)
    for col, path in enumerate(paths):
        footprint = np.asarray(path["footprint"], dtype=float)
        if (
            footprint.ndim != 2
            or footprint.shape[1] != 3
            or not np.isfinite(footprint).all()
        ):
            raise ValueError("Invalid swept footprint")
        x, y, radius = footprint.T
        for name in grays:
            indices = [i for i, move in enumerate(predicted) if name in move]
            blocked = np.full(len(items), name in path["blockers"])
            if indices:
                px, py = np.array([predicted[i][name] for i in indices]).T
                blocked[indices] = np.any(
                    (px[:, None] - x) ** 2 + (py[:, None] - y) ** 2 <= radius**2, axis=1
                )
            count[:, col] += blocked

    def priority(i):
        return (
            risks[i],
            count[i].min(),
            -int((count[i] == 0).sum()),
            count[i].sum(),
            -base[i],
        )

    return [items[i] for i in sorted(range(len(items)), key=priority)]


def orders(scene, deps, endpoints, groups):
    """A wall repair can only be reached after exhausting PHIS and CBS."""
    paths = [d for d in deps if d["status"] == "ok"]
    original = [p for p in paths if p["name"] == "original"]
    first, repair, bank = groups["initial"], groups["wall"], groups["bank"]

    def sort(ids, plans):
        return rank(scene, plans, {k: endpoints[k] for k in ids})

    base = sort(bank, [])[:64]
    out = {"geometry192": base, "extended": first + repair + base}
    for plans, label, expanded in [
        (original, "single", "single_target"),
        (paths, "rerank", "aware"),
    ]:
        last = sort(bank, plans)[:64]
        if label == "rerank":
            out["aware192"] = last
        if not plans:
            out[label] = out[expanded] = out["extended"]
            continue
        middle = sort(repair, plans)
        out[label] = sort(first, plans) + middle + last
        augmented = first + groups[expanded]
        seen = {key(*endpoints[k]) for k in augmented}
        out[expanded] = (
            sort(augmented, plans)
            + [k for k in middle if key(*endpoints[k]) not in seen]
            + last
        )
    return out
