"""Geometry bindings for the git-pinned Sahal generators and random proposals."""

import math
from contextlib import contextmanager
from functools import cached_property
from math import cos, sin
from types import SimpleNamespace as NS

import mujoco as mj
import numpy as np

from ...proposals import ph_groups
from . import bindings
from .envelope import cloud
from .model import FRONT, Refusal, place
from .motion import kind, names
from .proposals import propose
from .routes import Posture
from .vamp import kernel_enabled


class Candidates:
    def __init__(self, m, s, state, posture: Posture):
        self.m, self.s, self.state, self.p = m, s, state, posture
        self.hand = [
            i for i, n in enumerate(names(m)) if kind(n) == 0 and m.geom_contype[i]
        ]
        self.d = mj.MjData(m)
        state.restore(self.d)
        self.floor = (FRONT, FRONT + s.depth, -s.width / 2, s.width / 2)
        self.sampler = None
        propose(m, s, state.xy, 0.069, backend=self)
        if kernel_enabled("sample"):
            from .vamp.sampling import Sampler

            self.sampler = Sampler(self)
        else:
            self.sample_bank = None

    def bind(self, env, common, corridor):
        self.env, self.corridor = env, corridor
        self.blockers = common["ngr"].blockers(env, corridor)
        self.positions = {f"o{i}": tuple(xy) for i, xy in enumerate(self.state.xy)}
        env.data = self.d
        env.env._qadr = {n: 13 + 7 * i for i, n in enumerate(self.positions)}
        place(self.m, self.d, self.p.pose((FRONT, 0)))
        hull = np.vstack(list(cloud(self.m, self.d).values()))
        self.span = np.ptp(hull[:, 1])
        self.tip = np.ptp(hull[hull[:, 0] >= hull[:, 0].max() - 0.010, 1])
        self.forward = hull[:, 0].max() - FRONT
        common.update(
            push_start_back_distance=self.distance,
            gripper_width_m=lambda _, mode: (
                self.tip if mode == "jaw tips" else self.span
            ),
            sweep_skill=NS(
                toward_robot=lambda angle: False,
                SWEEP_HEIGHTS_M=(self.p.z,),
                sweep_between=self.skill,
            ),
        )

    def distance(self, env, xy, heading, height, cylinder):
        """Translate the target to a reachable reference, preserving its orientation.
        Hand-relative distance is translation invariant. Actual IK is checked later."""
        if self.sampler is not None:
            return self.sampler.distance(cylinder, heading)
        axis = np.array([cos(heading), sin(heading)])
        obj = self.m.geom(cylinder).id
        adr = env.env._qadr[cylinder]
        saved = self.d.qpos[adr : adr + 2].copy()

        def clear(distance):
            self.d.qpos[adr : adr + 2] = [FRONT, 0] + axis * distance
            mj.mj_fwdPosition(self.m, self.d)
            return all(
                mj.mj_geomDistance(self.m, self.d, i, obj, 0.006, None) >= 0.005
                for i in self.hand
            )

        try:
            lo, hi = 0.0, 0.14
            if not clear(hi):
                hi = 0.30
                if not clear(hi):
                    raise Refusal("start_distance")
            for _ in range(11):
                mid = (lo + hi) / 2
                if clear(mid):
                    hi = mid
                else:
                    lo = mid
            return hi
        finally:
            self.d.qpos[adr : adr + 2] = saved

    def skill(self, env, a, b):
        try:
            self.p.pose(a)
            self.p.pose(b)
            count = int(np.ceil(np.linalg.norm(np.subtract(b, a)) / self.p.speed * 100))
            return NS(refused=None, trajectory=range(count + 1))
        except Refusal as e:
            return NS(refused=str(e))

    def sources(self, env, common, **providers):
        self.common, self.src = common, NS(**providers)
        self.metrics = self.src.result

    @cached_property
    def phis(self):
        return self.src.planner.candidates(
            self.env, self.src.threshold, self.metrics, fallback=True
        )[0]

    def generate(self, label):
        a = self.src
        if label == "phis_native":
            return [p for p in self.phis if not p.fallback]
        if label == "phis_fallback":
            return self.phis
        if label == "group_cbs":
            return a.group.candidates(self.env, self.metrics)
        if label == "nearest":
            return a.planner.candidates(
                self.env, 0, self.metrics, fallback=True, grouping=False
            )[0]
        if label == "phis_paper":
            paper = bindings.bind_paper(
                ngr=self.common["ngr"],
                ph_sweep=a.ph,
                ph_groups=ph_groups,
                ph_planner=a.planner,
            )
            return paper._paper_candidates(
                self.env, a.ph.min_radius_m(self.env, "gripper")
            )
        if label == "im4m":
            return self.im4m()
        raise KeyError(label)

    def im4m(self):
        path = bindings.bind_push_from_path(
            **self.common,
            contextmanager=contextmanager,
            SHORTCUT_STEP_M=0.005,
        )
        planner = bindings.bind_historical(
            ngr=self.common["ngr"],
            cbs=self.src.solver,
            push_from_path=path,
            Step=bindings.bind_step().Step,
            CANDIDATE_KEY_MM=1,
        )
        self.metrics.no_candidates = 0
        failed, seen = {}, set()
        for _ in range(2):
            steps = planner._candidates(self.env, failed, self.metrics)
            if not steps:
                return
            for step in steps:
                key = planner._key(step)
                if key not in seen:
                    seen.add(key)
                    yield step
                    failed.setdefault(step.cylinder, []).append(step.goal_xy)

    def sample_bank(self, cfg, size):
        return self.sampler.bank(cfg, size)

    def accepts(self, a, b):
        x0, x1, y0, y1 = self.floor
        return (
            all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in (a, b))
            and np.linalg.norm(np.subtract(a, b)) >= 0.005
            and not self.skill(self.env, a, b).refused
        )

    @cached_property
    def draws(self):
        from ...actions import Action

        return bindings.bind_land_samples(
            Step=Action,
            push_start_back_distance=self.distance,
            sweep=self.common["sweep_skill"],
            MAX_DIRECTION_DEG=180.0,
            LENGTH_RANGE_M=(self.s.r, min(0.8 * self.s.depth, self.s.width / 2)),
            START_SIDEWAYS_M=self.s.r / 2,
            START_BACK_M=self.s.r / 2,
        )

    def uniform(self, rng):
        from ...actions import Action

        x0, x1, y0, y1 = self.floor
        box = (x0, x1 - self.forward, y0 + self.tip / 2, y1 - self.tip / 2)
        a, b = self.draws._uniform_points(box, rng)
        return Action("", tuple(a), tuple(b))

    def sample(self, label, rng, optimizer):
        from ...actions import Action, DrawExhausted

        for _ in range(500):
            try:
                if optimizer is not None:
                    optimizer.rng = rng
                    action = Action("cem", *optimizer.draw())
                elif label == "uniform":
                    action = self.uniform(rng)
                else:
                    targeted = label == "blocker"
                    names = (
                        self.blockers
                        if targeted and self.blockers
                        else list(self.positions)
                    )
                    action = self.draws._cylinder_step(
                        self.env, names, rng, targeted and not self.blockers
                    )
                if self.accepts(*action.pair):
                    return action
            except Refusal:
                pass
            self.metrics.redraws = getattr(self.metrics, "redraws", 0) + 1
        raise DrawExhausted("KUKA draw exhausted")

    def wall(self, blockers, previous):
        """Wall repair: retain the family order with level insertion and measured reach."""
        wall = bindings.bind_wall(variants=lambda row, pan: variants(row, pan))
        Stroke = wall.Stroke
        x0, x1, y0, y1 = self.floor
        r = self.s.r
        rx, ry = self.positions["o0"]

        def clip(x, y):
            return (
                np.clip(x, x0, x1 - self.forward - 0.002),
                np.clip(y, y0 + self.tip / 2, y1 - self.tip / 2),
            )

        def lateral(group, sign, start_dx, end_dx, extra=0.0):
            depth = max(self.positions[n][0] for n in group)
            direction = sign * math.pi / 2
            offsets = [
                self.distance(self.env, self.positions[n], direction, self.p.z, n)
                for n in group
            ]
            start = min(
                sign * (self.positions[n][1] - ry) - back
                for n, back in zip(group, offsets)
            )
            boundary = self.corridor.left_l_m if sign > 0 else -self.corridor.right_l_m
            travel = boundary + 2 * r - min(offsets) + extra
            return Stroke(
                " ".join(group),
                clip(depth + start_dx, ry + sign * start),
                clip(depth + end_dx, ry + sign * travel),
                "lateral" if start_dx == end_dx else "angled",
            )

        def variants(row, pan):
            dirty = [
                a for a in previous if a["stage"] in ("grasp_blocked", "carry_blocked")
            ][:2]
            for a in dirty:
                v = np.subtract(a["end"], a["start"])
                yield Stroke(
                    a["target"],
                    a["start"],
                    clip(*(a["end"] + r * v / np.linalg.norm(v))),
                    "extend",
                )
            if not blockers:
                return
            near = abs(ry) + self.span / 2 + 2 * r >= y1
            sides = [-1, 1] if ry > 0 else [1, -1]
            if abs(ry) < 2 * r:
                sides.sort(
                    key=lambda sign: (
                        -sign * sum(self.positions[n][1] - ry for n in blockers)
                    )
                )
            if near:
                for dx in (-r, -r / 2):
                    yield lateral(blockers, sides[0], dx, -dx / 2, r / 2)
            for a, b in ((-0.3, -0.3), (-1, 1)):
                for sign in sides:
                    yield lateral(blockers, sign, a * r, b * r)
            for a in dirty:
                x, y = a["start"]
                u, v = a["end"]
                yield Stroke(
                    a["target"],
                    clip(x - r / 2, y),
                    clip(u - r / 2, v + math.copysign(r, v - y)),
                    "shallow",
                )
            if near:
                n = max(blockers, key=lambda name: abs(self.positions[name][1]))
                x, y = self.positions[n]
                if abs(y) > y1 - self.span / 2 - 2 * r:
                    for shift in (0.8 * r, -0.35 * r):
                        yield Stroke(
                            n,
                            clip(x - self.forward - r - 0.005, y + sides[0] * shift),
                            clip(rx + r / 4, y + sides[0] * (shift + 0.4 * r)),
                            "along_wall",
                        )
                yield lateral(blockers[:1], sides[0], -1.5 * r, 1.5 * r, r / 2)
                yield lateral(blockers, sides[0], 0.4 * r, -0.4 * r, r / 4)
            for subset, a, b in (
                (blockers, 0.4, 0.5),
                (blockers[-1:], -0.8, 0.3),
                (blockers[:1], -0.6, 0.8),
                (blockers, 0.15, -1.2),
            ):
                for sign in sides:
                    yield lateral(subset, sign, a * r, b * r, r / 3)

        return wall.candidates(
            {"methods": {"phis_first": {"attempts": previous}}},
            None,
            allow_outward=True,
        )

    def historical(self, label, rng):
        from itertools import combinations

        from ...actions import Action

        module = bindings.bind_heuristic_sweep(
            **self.common,
            combinations=combinations,
            TARGET="o0",
            EDGE_PAST_M=0.030,
            ALIGN_TOLERANCE_RADII=1.0,
            CARRY_EXTRA_M=self.tip / 2,
            NOISE_SIGMA_M=self.s.r,
            NOISY_COPIES=10,
            LENGTH_RANGE_M=(self.s.r, 0.8 * self.s.depth),
        )
        if label == "random":
            for _ in range(200):
                a, b, _ = module.random_points(
                    rng, self.common["reachable_floor"](None)
                )
                yield Action("", tuple(a), tuple(b))
        elif label == "heuristic":
            self.env.env.cyls = list(self.positions)
            for step in module.heuristic_candidates(
                self.env, self.corridor, self.blockers, rng
            ):
                yield Action(" ".join(step.cylinders), step.start_xy, step.end_xy)
        else:
            raise ValueError(label)
