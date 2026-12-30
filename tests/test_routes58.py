"""Paired stock VAMP and reusable route searches, including both KD tree sizes."""

import mujoco
import numpy as np
import pytest

from shelf_search.robots.kuka import vamp
from shelf_search.robots.so101.runtime import so101_vamp


@pytest.fixture(params=[vamp, so101_vamp], ids=["KUKA", "SO101"])
def adapter(request):
    lib = request.param
    try:
        lib._load()
    except (AttributeError, OSError):
        pytest.skip("build the robot's VAMP adapter")
    return lib


def barrier(lib, height):
    # The first two joints move a sphere around a box. The remainder affect
    # joint-space distances, so the high barrier takes enough samples to split
    # the pinned KDTreeBatch index. Two inactive pad geoms complete the iiwa API.
    links = []
    for index, name in enumerate(lib.JOINTS):
        axis = "0 0 1" if index == 0 else "0 1 0"
        links.append(
            f'<body><joint name="{name}" axis="{axis}" range="-1.57 1.57"/>'
            '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
        )
        if index == 1:
            links.append(
                '<geom name="A3" pos="1 0 0" size=".01"/>'
                '<geom name="B3" contype="0" conaffinity="0" size=".01"/>'
                '<geom name="C3" contype="0" conaffinity="0" size=".01"/>'
            )
    return mujoco.MjModel.from_xml_string(
        '<mujoco><compiler angle="radian"/><worldbody>'
        f'<body pos="0.5 0 0"><freejoint/><geom type="box" size="0.6 0.15 {height}"/></body>'
        + "".join(links)
        + "</body>" * len(lib.JOINTS)
        + "</worldbody></mujoco>"
    )


def compare(lib, model, start, goal, monkeypatch, **kwargs):
    def run(reference):
        monkeypatch.setenv("SHELF_VAMP_REFERENCE", str(int(reference)))
        return lib.solve(model, model.qpos0, start, goal, **kwargs)

    expected, info = run(True)
    for _ in range(2):
        path, actual = run(False)
        assert info == actual
        if expected is None:
            assert path is None
        else:
            assert expected.tobytes() == path.tobytes()
    return info


def test_routes_match_after_tree_growth_and_model_change(adapter, monkeypatch):
    monkeypatch.setenv("KUKA_SIMD", "0")
    large = barrier(adapter, 0.3 if adapter is vamp else 0.4)
    small = barrier(adapter, 0.04)
    q = np.zeros(len(adapter.JOINTS))
    q[0] = -0.7
    for model in (small, large, small):
        log = compare(adapter, model, q, -q, monkeypatch, seed=0, iterations=1000)
        assert log["status"] == "path"
        assert log["raw_nodes"] > 2
        if model is large:
            assert log["iterations"] > 500
        else:
            assert log["iterations"] < 128
    log = compare(adapter, large, q, -q, monkeypatch, seed=2**32 - 1, iterations=1)
    assert log["status"] == "exhausted"
    assert log["iterations"] == 1


def test_validation_and_revalidation(adapter, monkeypatch):
    model = barrier(adapter, 0.3)
    a = np.zeros(len(adapter.JOINTS))
    b = a.copy()
    b[0] = -0.7
    assert compare(adapter, model, a, b, monkeypatch)["status"] == "start_collision"
    assert compare(adapter, model, b, a, monkeypatch)["status"] == "goal_collision"
    info = compare(adapter, model, b, b, monkeypatch)
    assert info["status"] == "path"
    assert info["iterations"] == 0
    assert info["raw_nodes"] == 2
    assert info["checks"] == 18


def test_probe_lifetime_and_invalidation(adapter):
    from shelf_search.robots.workspace import route_buffers

    width = len(adapter.JOINTS)
    model = barrier(adapter, 0.3)
    with route_buffers(model, width) as first:
        first[0].qpos[:] = 1
        first[2][:] = 123
        with route_buffers(model, width) as nested:
            assert nested[0] is not first[0]
            assert not np.shares_memory(nested[1], first[1])
            assert not np.shares_memory(nested[2], first[2])
    with route_buffers(model, width) as reused:
        assert reused is first
        np.testing.assert_array_equal(reused[0].qpos, model.qpos0)
        assert not np.any(reused[2])
    with route_buffers(barrier(adapter, 0.05), width) as replaced:
        assert replaced[0] is not first[0]


def test_copied_routes_are_durable(adapter):
    model = barrier(adapter, 0.04)
    start = np.zeros(len(adapter.JOINTS))
    start[0] = -0.7
    path, info = adapter.solve(model, model.qpos0, start, -start, iterations=1000)
    assert path is not None
    saved = path.copy()
    adapter.solve(model, model.qpos0, -start, -start)
    np.testing.assert_array_equal(path, saved)
    assert info["path_rad"] == saved.tolist()


def test_obstacle_pose_refreshed_between_queries(adapter):
    model = barrier(adapter, 0.3)
    arm = np.zeros(len(adapter.JOINTS))
    away = model.qpos0.copy()
    away[0] += 5.0
    for world, expected in [
        (model.qpos0, "start_collision"),
        (away, "path"),
        (model.qpos0, "start_collision"),
    ]:
        _, info = adapter.solve(model, world, arm, arm)
        assert info["status"] == expected
