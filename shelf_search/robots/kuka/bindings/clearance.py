"""Bind grasp geometry, contact and feedback to scene-local ranking."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


def bind_ngr(*, shelf_layout, **_):
    @dataclass(frozen=True)
    class Corridor:
        """A strip on the board along the ray from `origin_xy` (the pan axis) through the red. Coordinates: s along
        `axis` from the origin, l along `across` (the axis turned 90 deg to the robot's left). Metres."""

        origin_xy: np.ndarray
        axis: np.ndarray
        across: np.ndarray
        near_s_m: float
        far_s_m: float
        right_l_m: float
        left_l_m: float

        def coordinates(self, xy: np.ndarray) -> tuple[float, float]:
            """(s, l) of a world point."""
            offset = np.asarray(xy, dtype=np.float64)[:2] - self.origin_xy
            return (float(offset @ self.axis), float(offset @ self.across))

        def world(self, s_m: float, l_m: float) -> np.ndarray:
            """The world xy of corridor coordinates (s, l)."""
            return self.origin_xy + s_m * self.axis + l_m * self.across

        def overlap_m(self, xy: np.ndarray, radius_m: float) -> float:
            """How far a disc of `radius_m` at `xy` reaches into the strip (positive: overlapping; negative: the gap)."""
            s, l = self.coordinates(xy)
            ds = max(self.near_s_m - s, 0.0, s - self.far_s_m)
            dl = max(self.right_l_m - l, 0.0, l - self.left_l_m)
            if ds == 0 and dl == 0:
                return radius_m + min(
                    s - self.near_s_m,
                    self.far_s_m - s,
                    l - self.right_l_m,
                    self.left_l_m - l,
                )
            return radius_m - float(np.hypot(ds, dl))

    def blockers(env, corridor) -> list[str]:
        """Grays on the board whose footprint overlaps the corridor, nearest the front edge first."""
        inner = env.env
        radius = shelf_layout.CYL_RADIUS
        found = []
        for name in inner.grays:
            xy = inner.cylinder_pose(name)["pos"][:2]
            if inner.layout.on_board(xy) and corridor.overlap_m(xy, radius) > 0:
                found.append((corridor.coordinates(xy)[0], name))
        return [name for _, name in sorted(found)]

    return SimpleNamespace(Corridor=Corridor, blockers=blockers)


def bind_footprint(*, mujoco, **_):
    def _footprint(model, data, geoms, radius, floor, top):
        """Project low collision geometry to discs, dilated by the gray radius."""
        for geom in geoms:
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            rot = data.geom_xmat[geom].reshape(3, 3)
            box = model.geom_aabb[geom]
            center = data.geom_xpos[geom] + rot @ box[:3]
            extent = abs(rot[2]) @ box[3:]
            if center[2] - extent > top or center[2] + extent < floor:
                continue
            size = model.geom_size[geom]
            kind = model.geom_type[geom]
            if kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                reach = size[0] + size[1] * np.linalg.norm(rot[:2, 2])
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                reach = size[0]
            else:
                reach = min(
                    np.linalg.norm(box[3:]), np.linalg.norm(abs(rot[:2]) @ box[3:])
                )
            yield (float(center[0]), float(center[1]), float(radius + reach))

    from shelf_search.robots.footprint import footprints as _footprints

    return SimpleNamespace(_footprint=_footprint, _footprints=_footprints)


def bind_contact(*, CONTACT, _contacts, _projection, **_):
    def contact_graph(positions, start, end):
        """Directed potential contacts and maximum transmitted travel per disc.

        Each direct jaw contact is a root edge. Positive projection gives a
        topological order. Retain the largest travel if two paths converge.
        """
        _, _, length, (ux, uy) = _projection(start, start, end)
        along = {n: x * ux + y * uy for n, (x, y) in positions.items()}
        edges = {"jaw": {}}
        travel = dict.fromkeys(positions, 0.0)
        for at, n in _contacts(positions, start, end):
            travel[n] = length - at
            edges["jaw"][n] = at
        for n in sorted(positions, key=along.get):
            t = travel[n]
            if t <= 0:
                continue
            x, y = positions[n]
            edges[n] = {}
            for m, (u, v) in positions.items():
                ds = along[m] - along[n]
                lateral = abs((u - x) * uy - (v - y) * ux)
                if ds <= 0 or lateral >= CONTACT:
                    continue
                gap = max(0.0, ds - (CONTACT**2 - lateral**2) ** 0.5)
                if t > gap:
                    edges[n][m] = gap
                    travel[m] = max(travel[m], t - gap)
        return (edges, travel)

    return SimpleNamespace(contact_graph=contact_graph)


def bind_feedback(
    *, Mapping, _diversity, _failure_penalty, _paths, _rank_utility, score, **_
):
    def order(positions, blockers, candidates, mode):
        """Yield frozen-bank indices one at a time, accepting a failed outcome.

        ``geometry`` is the historical stable decreasing ``land_rank.score``.
        ``diverse`` greedily combines that fixed score with distance from paths
        already selected.  ``feedback`` starts from the same rule and, after a
        non-empty mapping, adds a local penalty around the failed endpoint(s).
        An empty mapping is deliberately a no-op, so it is a paired blind control.
        """
        if mode not in {"geometry", "diverse", "feedback"}:
            raise ValueError("unknown feedback23 mode: " + repr(mode))
        paths = _paths(candidates)
        n = len(paths)
        if mode == "geometry":
            scores = [score(positions, blockers, *path) for path in paths]
            yield from sorted(range(n), key=lambda i: scores[i], reverse=True)
            return
        base = np.asarray(
            [score(positions, blockers, *path) for path in paths], dtype=float
        )
        rank = _rank_utility(base)
        selected = []
        penalties = np.zeros(n, dtype=float)
        for _ in range(n):
            remaining = np.ones(n, dtype=bool)
            remaining[selected] = False
            diversity = _diversity(paths, selected)
            value = rank + 0.45 * diversity - penalties
            value[~remaining] = -np.inf
            index = int(np.argmax(value))
            outcome = yield index
            selected.append(index)
            if mode == "feedback" and outcome is not None:
                if not isinstance(outcome, Mapping):
                    raise TypeError("feedback outcome must be a mapping")
                if outcome:
                    penalties += _failure_penalty(paths, index, outcome)

    return SimpleNamespace(order=order)


def bind_rank(*, predict, score, **_):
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
                or (not np.isfinite(footprint).all())
            ):
                raise ValueError("Invalid swept footprint")
            x, y, radius = footprint.T
            for name in grays:
                indices = [i for i, move in enumerate(predicted) if name in move]
                blocked = np.full(len(items), name in path["blockers"])
                if indices:
                    px, py = np.array([predicted[i][name] for i in indices]).T
                    blocked[indices] = np.any(
                        (px[:, None] - x) ** 2 + (py[:, None] - y) ** 2 <= radius**2,
                        axis=1,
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

    return SimpleNamespace(rank=rank)
