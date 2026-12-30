"""Bounded, robot-local reuse for KUKA grasps and geometric ranking.

A pick depends on the target XY alone (given the scene). Parked planning
also depends on the full target pose and the remaining parked coordinates.
A swept footprint belongs to the returned path, including any RRT repairs.
None of these caches can authorize a grasp in a populated scene.
"""

import hashlib
import os
import pickle
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from .model import Refusal
from .motion import pick
from .routes import Checks, grasps

# These are ranking tolerances only. Even a small pose change can alter IK or
# trigger an RRT repair, so compare every command against the original path.
_POSITION_M = 10e-6
_ROTATION_RAD = 10e-6
_JOINT_L1_RAD = 10e-6
_PADDING_M = 50e-6


def _near_pose(a, b):
    if not np.linalg.norm(a[:3] - b[:3]) <= _POSITION_M:
        return False
    # Unit quaternions q and -q represent the same rotation. Chord length
    # avoids the loss of precision of arccos near zero rotation.
    u, v = a[3:], b[3:]
    if not all(abs(np.linalg.norm(q) - 1) < 1e-9 for q in (u, v)):
        return False
    return min(np.linalg.norm(u - v), np.linalg.norm(u + v)) <= 2 * np.sin(
        _ROTATION_RAD / 4
    )


@dataclass
class _Projection:
    pose: np.ndarray
    command: tuple
    discs: list | np.ndarray

    def near(self, pose, command):
        if len(command) != len(self.command) or not _near_pose(self.pose, pose):
            return False
        for (phase, data), (label, rows) in zip(self.command, command):
            if phase != label or rows.dtype != np.float64 or len(data) != rows.nbytes:
                return False
            delta = rows - np.frombuffer(data, dtype=np.float64).reshape(rows.shape)
            if not np.all(np.abs(delta).sum(axis=1) <= _JOINT_L1_RAD):
                return False
        return True

    @cached_property
    def padded(self):
        # Heuristic allowance for changes in the projection, never a bound
        # used to certify collision freedom. Do not inflate on successive hits.
        if isinstance(self.discs, np.ndarray):
            result = self.discs.copy()
            result[:, 2] += _PADDING_M
            return result
        return [(x, y, r + _PADDING_M) for x, y, r in self.discs]


def _pick(scene, target, *params):
    return pick(scene, [np.frombuffer(target, dtype=np.float64)], *params)


class GraspReuse:
    def __init__(self):
        # Just over four complete banks. Requests often stop at the first grasp.
        self._pick = lru_cache(maxsize=128)(_pick)
        self.rank_reuse = os.environ.get("KUKA_RANK_REUSE") == "1"
        self._target = self._parked = None
        self.sweeps = {}
        self.plans = {}
        self.hits = Counter()

    def grasps(self, scene, xy):
        target = np.asarray(xy[0], dtype=np.float64).tobytes()

        def cached(s, _, *params):
            # The caller may hand a successful plan to an external consumer.
            plan = self._pick(s, target, *params)
            return [(phase, rows.copy()) for phase, rows in plan]

        yield from grasps(scene, xy, picker=cached)

    def parked(self, model, scene, parked):
        # MuJoCo models are mutable. Include meshes, filters, joint limits,
        # fixture edits and solver options once per dependency bank.
        signature = hashlib.sha256(pickle.dumps(model, protocol=5)).digest()
        target = (signature, scene, parked.pose[:7].tobytes())
        scope = target[:2] if self.rank_reuse else target
        if scope != self._target:
            self.sweeps = {}
            self._target = scope
        key = (target, parked.pose[7:].tobytes())
        if key != self._parked:
            self.plans = {}
            self._parked = key
        return _ParkedChecks(model, scene, parked, self)


class _ParkedChecks(Checks):
    """Only used for the parked dependency scan, always with the same seed."""

    def __init__(self, model, scene, parked, reuse):
        super().__init__(model, scene, parked, 0)
        # Keep the original bank even if a second generator starts scanning
        # a different state before this one finishes.
        self.plans, self.sweeps = reuse.plans, reuse.sweeps
        self.rank_reuse = reuse.rank_reuse
        self.hits = reuse.hits
        self.ready = {}

    def path(self, phase, rows, payload=None):
        # Multiple axial offsets share the same ready motion. Recheck the
        # endpoint to leave MuJoCo in the same state as the full path.
        if phase != "ready" or payload is not None:
            return super().path(phase, rows, payload)
        key = rows.tobytes()
        if key in self.ready:
            self.hits["ready"] += 1
            q, samples = self.ready[key]
            self.forward(q)
            self.samples += samples - 1
            return
        before = self.samples
        super().path(phase, rows)
        self.ready[key] = self.d.qpos[:13].copy(), self.samples - before

    def plan(self, name, plan):
        # Names identify a fixed, ordered pick grid within one parked bank.
        if name not in self.plans:
            try:
                command = self.grasp(plan)
            except Refusal as error:
                command = str(error)
            self.plans[name] = command
        else:
            self.hits["parked"] += 1
        command = self.plans[name]
        if isinstance(command, str):
            raise Refusal(command)
        return command

    def sweep(self, name, command, scan):
        # A change to the parked scene can change a repaired approach or pull.
        key = tuple((phase, rows.tobytes()) for phase, rows in command)
        cached = self.sweeps.get(name)
        if (
            cached
            and cached.command == key
            and cached.pose.tobytes() == self.base.tobytes()
        ):
            self.hits["footprint"] += 1
            hits, _ = scan(False)
            discs = cached.discs
        elif self.rank_reuse and cached and cached.near(self.base, command):
            self.hits["near_footprint"] += 1
            hits, _ = scan(False)
            discs = cached.padded
        else:
            self.hits["projected"] += 1
            hits, discs = scan(True)
            self.sweeps[name] = _Projection(self.base.copy(), key, discs)
        return hits, discs.copy() if isinstance(discs, np.ndarray) else list(discs)
