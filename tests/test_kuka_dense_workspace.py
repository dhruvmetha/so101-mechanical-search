"""Exercise one worker across changing SIMD scenes, phases and model edits."""

import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import mujoco as mj
import numpy as np
import pytest

from shelf_search.robots.kuka import routes, vamp
from shelf_search.robots.kuka.dynamics import Objects
from shelf_search.robots.kuka.model import Scene, build
from shelf_search.robots.kuka.motion import pick
from shelf_search.robots.kuka.vamp import dense


@pytest.fixture
def clutter(monkeypatch):
    try:
        lib = vamp._library()
    except OSError:
        pytest.skip("KUKA library not built")
    if not hasattr(lib, "iiwa_dense_v2"):
        pytest.skip("Rebuild KUKA library with workspace support")
    monkeypatch.setenv("KUKA_DENSE_REUSE", "1")
    monkeypatch.setenv("KUKA_SIMD_AUDIT", "1")
    xy = [[0.96, 0], [0.95, -0.12], [1.04, 0.13]]
    scene = Scene()
    model = build(scene, xy)
    state = Objects.read(mj.MjData(model))
    return routes.Checks(model, scene, state, seed=0), pick(scene, xy, 0.069)


def compare(monkeypatch, checks, q, payload=None, pads=False, min_z=-np.inf):
    rules = routes._rules(tuple(checks.tags), pads, np.isfinite(min_z))
    for reuse in ("0", "1"):
        monkeypatch.setenv("KUKA_DENSE_REUSE", reuse)
        data = mj.MjData(checks.m)
        data.qpos[:] = checks.d.qpos
        with dense.statistics() as counts:
            end = dense.validate(checks.m, data, q, rules, payload, pads, min_z)
        if reuse == "0":
            reference = end, counts, data.qpos.copy()
        else:
            assert (end, counts) == reference[:2]
            np.testing.assert_array_equal(data.qpos, reference[2])
    return end, counts["certified"]


def test_workspace_refreshes_poses_bounds_and_collision_filters(clutter, monkeypatch):
    checks, plan = clutter
    q = dense.configurations(plan[1][1][::4], None)
    obstacle = checks.m.geom("o1")
    radius = obstacle.size[0]
    end, clear = compare(monkeypatch, checks, q)
    assert end == len(q) and clear > 0

    # Enlarge only the cylinder bounds, then change its active pairs.
    obstacle.size[0] = 0.07
    assert compare(monkeypatch, checks, q)[1] < clear
    obstacle.contype[0] = obstacle.conaffinity[0] = 0
    assert compare(monkeypatch, checks, q)[1] == clear

    obstacle.size[0] = radius
    obstacle.contype[0] = obstacle.conaffinity[0] = 1
    assert compare(monkeypatch, checks, q) == (end, clear)
    checks.d.qpos[20:22] = [0.90, -0.04]
    assert 0 < compare(monkeypatch, checks, q)[0] < len(q)
    # An unsupported model must drop all certificates, then recover.
    obstacle.margin[0] = 0.001
    assert compare(monkeypatch, checks, q)[1] == 0
    obstacle.margin[0] = 0
    assert compare(monkeypatch, checks, q)[1] > 0


def test_workspace_switches_payload_and_pad_policy(clutter, monkeypatch):
    checks, plan = clutter
    payload = checks.attachment(plan[3][1][-1])
    q = dense.configurations(plan[5][1][::5], checks.q)
    min_z = checks.base[2] + 0.004
    end, clear = compare(monkeypatch, checks, q, payload, True, min_z)
    assert end == len(q) and clear > 0
    # Reverse the lift so the minimum height is crossed in an interior lane.
    down = dense.configurations(plan[4][1][::-1], checks.q)
    stop, _ = compare(monkeypatch, checks, down, payload, True, min_z)
    higher, _ = compare(monkeypatch, checks, down, payload, True, min_z + 0.003)
    shifted = payload[0] + [0, 0, 0.005], payload[1]
    lower, _ = compare(monkeypatch, checks, down, shifted, True, min_z + 0.003)
    assert 0 < lower < higher < stop < len(down)
    close = dense.configurations(plan[2][1], checks.q)
    assert compare(monkeypatch, checks, close, pads=True)[0] == len(close)
    assert 0 < compare(monkeypatch, checks, close, pads=False)[0] < len(close)
    assert compare(monkeypatch, checks, q, payload, True, min_z) == (end, clear)


def test_workers_own_separate_workspaces(clutter):
    checks, plan = clutter
    q = dense.configurations(plan[1][1][::4], None)
    rules = routes._rules(tuple(checks.tags), False, False)
    barrier = Barrier(2, timeout=10)

    def run(blocked):
        data = mj.MjData(checks.m)
        if blocked:
            data.qpos[20:22] = [0.90, -0.04]
        for _ in range(2):
            barrier.wait()
            end = dense.validate(checks.m, data, q, rules, None, False, -np.inf)
            assert (end < len(q)) == blocked
        worker = dense._worker.workspace
        return worker.handle, weakref.ref(worker)

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, (False, True))
    assert a[0] != b[0]
    assert a[1]() is b[1]() is None
