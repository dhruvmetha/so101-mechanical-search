"""Compare the packed KUKA paths with the phase-by-phase Python reference."""

from types import SimpleNamespace

import numpy as np
import pytest

from shelf_search.robots.kuka import routes, vamp
from shelf_search.robots.kuka.adapter import Kuka
from shelf_search.robots.kuka.model import Refusal
from shelf_search.robots.kuka.vamp import dense


@pytest.mark.parametrize("limit", [None, 0.58])
def test_packed_samples_match_dense(limit):
    rows = np.random.default_rng(62).random((48, 8))
    rows[10:14] = rows[9]
    ref = []
    for u in routes.dense(rows):
        q = routes.joints(u)
        if limit is not None:
            q[7:] = [min(limit, u[7]), -min(limit, u[7])] * 3
        ref.append(q)
    np.testing.assert_array_equal(dense.configurations(rows, limit), ref)


def test_rules_match_phase_contacts():
    tags = ("link4", "A3", "B3", "C3", "o0", "o1", "o2", "floor", "roof", "side-1")
    checker = SimpleNamespace(
        pairs={
            (i, j): tuple(sorted((a, b), key=routes.kind))
            for i, a in enumerate(tags)
            for j, b in enumerate(tags)
        }
    )
    for phase in (
        "ready",
        "approach",
        "close",
        "hold",
        "lift",
        "pull",
        "finish",
        "stroke",
    ):
        rules = routes._rules(
            tags,
            phase in ("close", "hold", "lift", "pull", "finish"),
            phase in ("pull", "finish"),
        )
        for i, j in checker.pairs:
            for d in (-0.000501, -0.0005, 0):
                data = SimpleNamespace(contact=[SimpleNamespace(geom=(i, j), dist=d)])
                try:
                    routes.Checks._check_contacts(checker, data, phase)
                    allowed = True
                except Refusal:
                    allowed = False
                assert allowed == (
                    rules[i, j] == 1 or (rules[i, j] == 2 and d >= -0.0005)
                )


def test_packed_valid_refusal_and_terminal_state(monkeypatch):
    try:
        lib = vamp._library()
    except OSError:
        pytest.skip("KUKA library not built")
    if not hasattr(lib, "iiwa_dense_v1"):
        pytest.skip("rebuild native KUKA library")
    robot = Kuka(0, fixture="kuka_wide")
    _, plan = next(routes.grasps(robot.s, robot.xy))
    for blocked in (False, True):
        trials = []
        for mode in ("0", "1"):
            monkeypatch.setenv("KUKA_SIMD", mode)
            monkeypatch.setenv("KUKA_SIMD_AUDIT", "1")
            checks = routes.Checks(robot.m, robot.s, robot.root, 0)
            if not blocked:
                checks.d.qpos[20::7] = -np.arange(1, len(robot.xy))
            with dense.statistics() as counters:
                try:
                    checks.grasp(plan)
                    reason = ""
                except Refusal as exc:
                    reason = str(exc)
            trials.append((reason, checks.samples, checks.d.qpos.copy()))
        assert trials[0][:2] == trials[1][:2]
        assert bool(trials[0][0]) == blocked
        np.testing.assert_array_equal(trials[0][2], trials[1][2])
        if not blocked:
            assert counters["certified"] > 0
