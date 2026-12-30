"""Differential checks of reusable trajectory, IK and collision storage."""

from copy import copy

import mujoco as mj
import numpy as np
import pytest

from shelf_search.robots.kuka import motion, vamp
from shelf_search.robots.kuka.vamp import dense, trajectory
from shelf_search.robots.kuka.vamp.scan import ScanBuffers
from shelf_search.robots.so101.runtime import fixture, so101_vamp
from shelf_search.robots.so101.runtime.common import cylinder_size
from shelf_search.robots.so101.runtime.skills import sweep
from shelf_search.robots.so101.runtime.so101_vamp import geometry
from shelf_search.robots.so101.runtime.so101_vamp import ik as native_ik
from shelf_search.robots.so101.runtime.so101sim import (
    SHELF_SCENE_PATH,
    ik,
    primitives,
    units,
)


def require(adapter, symbol):
    try:
        getattr(adapter._library(), symbol)
    except (AttributeError, OSError):
        pytest.skip(f"build native library with {symbol}")


def test_dense_packing_growth_and_shorter_prefix():
    require(vamp, "iiwa_pack_v1")
    work = ScanBuffers()
    rows = np.random.default_rng(58).normal(size=(201, 8))
    rows[4:18] = rows[3]
    rows[30:33, 7] = -0.0
    for limit in (None, 0.52, 0.0):
        for block in (rows[:1], rows, rows[::-3], rows[4:18]):
            ref = dense.configurations(block, limit)
            result = dense.configurations(block, limit, buffers=work)
            assert result.tobytes() == ref.tobytes()
    assert work.growths == 2


def test_kuka_trajectory_does_not_publish_scratch(monkeypatch):
    require(vamp, "iiwa_trajectory_v1")
    monkeypatch.setenv("KUKA_KERNELS", "")
    start = (0.68, -0.0, 0.38, -0.03, 0.58)
    end = (0.82, -0.0, 0.39, 0.06, 0.61)
    spec = ("cross", start, end, 0.5)
    _, expected = motion.segment(*spec)
    ((_, result),) = trajectory.segments([spec])
    trajectory.segments([spec] * 7)
    _, work = trajectory._worker.trajectory
    before = work.growths
    trajectory.segments([("back", end, start, 0.4)])
    assert before == work.growths
    assert result.tobytes() == expected.tobytes()


def test_so101_trace_probe_refresh_and_model_switch(monkeypatch):
    require(so101_vamp, "so101_side_v1")
    m = mj.MjModel.from_xml_path(str(SHELF_SCENE_PATH))
    monkeypatch.setenv("SO101_KERNELS", "ik")
    workspace = ik.side_workspace(m)
    target = (0.38, -0.025, 0.12)
    saved, _ = ik.solve_side(m, target)
    original = saved.tobytes()
    workspace.data.qpos[:] = np.nan
    m.jnt_range[m.joint("elbow_flex").id, 1] = 1.0
    kwargs = {"max_iters": 3, "restarts": 1, "gripper": 0.3}
    result, info = ik.solve_side(m, target, **kwargs)
    assert ik.side_workspace(m) is workspace
    assert saved.tobytes() == original
    assert ik.side_workspace(copy(m)) is not workspace
    monkeypatch.setenv("SO101_KERNELS", "")
    expected, reference = ik.solve_side(m, target, **kwargs)
    assert result.tobytes() == expected.tobytes() and info == reference


def test_so101_retime_storage_and_durable_output(monkeypatch):
    require(so101_vamp, "so101_retime_v1")
    rng = np.random.default_rng(2)
    q = rng.uniform(-0.2, 0.2, size=(128, 5))
    q[4:9] = q[3]
    grips = np.full(128, 8.5)
    q[0, 2] = -0.0
    for dtype in (np.float64, np.float32):
        arms = q.astype(dtype)
        monkeypatch.setenv("SO101_KERNELS", "")
        expected = primitives._retime(arms, grips)
        monkeypatch.setenv("SO101_KERNELS", "ik")
        result = primitives._retime(arms, grips)
        _, work = native_ik._worker.trajectory
        before = work.growths
        primitives._retime(arms[::-1], grips)
        assert before == work.growths
        assert result.tobytes() == expected.tobytes()


def test_so101_collision_refresh_live_objects_and_conversion(monkeypatch):
    require(so101_vamp, "so101_geometry_v1")
    size, heights = cylinder_size.current(), sweep.SWEEP_HEIGHTS_M
    env, _ = fixture.setup_sweep()
    try:
        env.reset_scene(red_xy=(0.45, 0.08), gray_xys={"cyl_gray_0": (0.38, 0)})
        commands = []
        for mode in ("", "ik,dense", "ik,dense"):
            monkeypatch.setenv("SO101_KERNELS", mode)
            plan = sweep.sweep_between(env, (0.38, -0.06), (0.38, 0))
            assert plan.refused is None
            commands.append(plan.trajectory)
        assert commands[0].tobytes() == commands[1].tobytes() == commands[2].tobytes()
        assert not np.shares_memory(commands[1], commands[2])
        work = geometry.workspace(env, probe=True)
        inner = env.env
        gray = inner._geom["cyl_gray_0"]
        before = work.buffers.growths
        rows = np.random.default_rng(3).uniform(0, 5, (8, 6)).astype(np.float32)
        for active in (True, False, True):
            grays = {"cyl_gray_0": (0.38, 0)} if active else {}
            env.reset_scene(red_xy=(0.45, 0.08), gray_xys=grays)
            commands = work.commands(rows[::-1], inner._gripper_range)
            assert (
                commands.tobytes()
                == units.to_rad(rows[::-1], inner._gripper_range).tobytes()
            )
            work.run(env, geometry.Query.ENTRY, commands)
            assert bool(work.roles[gray] & 4) == active
            assert work is geometry.workspace(env, probe=True)
        assert work.buffers.growths == before
        env._probe_model = copy(env._probe_model)
        assert geometry.workspace(env, probe=True) is not work
    finally:
        env.close()
        cylinder_size.use(size)
        sweep.SWEEP_HEIGHTS_M = heights
