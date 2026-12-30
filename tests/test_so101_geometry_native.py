"""Compare the batched geometric queries to the original frame-by-frame checks."""

import ctypes as ct

import numpy as np
import pytest

from shelf_search.robots.so101.adapter import SO101
from shelf_search.robots.so101.runtime import (
    carry,
    entry,
    grasp_clearance,
    release,
    so101_vamp,
)
from shelf_search.robots.so101.runtime.so101_vamp.geometry import workspace
from shelf_search.robots.so101.runtime.so101sim import side_primitives as sp
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET


@pytest.fixture(scope="module")
def scene():
    try:
        _ = so101_vamp._library().so101_geometry_v1
    except (AttributeError, OSError):
        if so101_vamp.kernel_enabled("scan") or so101_vamp.kernel_enabled("dense"):
            raise
        pytest.skip("build SO-101 native geometry")
    robot = SO101(2905)
    try:
        env = robot.env
        xy = env.env.cylinder_pose(TARGET)["pos"][:2]
        pick = sp.pick(env.model, env.geo, xy, env.open_value)
        pull = sp.pull(env.model, env.geo, env.geo.on_ray(xy, env.geo.aisle_x))
        yield env, pick, pull
    finally:
        robot.close()


@pytest.mark.parametrize("offset", [False, True])
def test_fresh_pose_scan_and_storage_reuse(scene, monkeypatch, offset):
    env, pick, pull = scene
    root = env.data.qpos.copy()
    original_time = env.data.time
    previous = None
    try:
        for parked in (False, True, False):
            if parked:
                grasp_clearance._park_grays(env)
            else:
                env.data.qpos[:] = root
            state = env.data.qpos.copy()
            args = env, pick, pull
            monkeypatch.setenv("SO101_KERNELS", "")
            reference = grasp_clearance._contacts(*args, actual_offset=offset)
            monkeypatch.setenv("SO101_KERNELS", "scan")
            actual = grasp_clearance._contacts(*args, actual_offset=offset)
            assert actual[:2] == reference[:2]
            assert np.asarray(actual[2]).tobytes() == np.asarray(reference[2]).tobytes()
            assert bool(actual[0] or actual[1]) != parked
            if parked:
                assert workspace(env).positions is previous
            previous = workspace(env).positions
            np.testing.assert_array_equal(state, env.data.qpos)
            assert original_time == env.data.time
    finally:
        env.data.qpos[:] = root
        import mujoco

        mujoco.mj_forward(env.model, env.data)


def test_first_contact_and_payload(scene, monkeypatch):
    env, pick, pull = scene
    held = carry.attachment(env, pick[0])

    def calls(view):
        return (
            entry._collision(view, pick),
            entry._collision(view, pick, allow_target=True),
            view._path_hit(pick),
            carry.check(view, pull, held),
        )

    for view in (env, release.geometric_view(env, 0.001), env):
        monkeypatch.setenv("SO101_KERNELS", "")
        ref = calls(view)
        monkeypatch.setenv("SO101_KERNELS", "dense")
        assert calls(view) == ref
        assert workspace(view, probe=True).model is view._probe_model
        assert ref[0] is not None


def test_no_native_heap_requests(scene, monkeypatch):
    env, pick, pull = scene
    read = getattr(so101_vamp._library(), "read_allocations", None)
    if read is None:
        pytest.skip("requires allocation build")
    read.argtypes = [ct.POINTER(ct.c_size_t)]
    read.restype = None
    counts = (ct.c_size_t * 2)()
    monkeypatch.setenv("SO101_KERNELS", "scan,dense,ik")
    for _ in range(2):
        read(counts)
        entry._collision(env, pick)
        grasp_clearance._contacts(env, pick, pull)
        read(counts)
        assert list(counts) == [0, 0]
