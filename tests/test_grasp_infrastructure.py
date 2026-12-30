"""Differential checks for the two native trajectory checkers and parked pulls."""

import ctypes as ct
from unittest.mock import patch

import numpy as np
import pytest

from shelf_search import make_env
from shelf_search.robots.so101.runtime import grasp, grasp_clearance, so101_vamp


def test_parked_paths_and_independent_results(monkeypatch):
    try:
        stats = so101_vamp._library().shelf_simd_stats_v1
    except (AttributeError, OSError):
        pytest.skip("requires joint SIMD build")
    stats.argtypes = [ct.POINTER(ct.c_size_t)]
    stats.restype = None
    counts = (ct.c_size_t * 2)()
    problem = make_env(robot="so101", slot=542, sweep_planning="lazy")
    try:
        env = problem.backend.env
        grasp_clearance._park_grays(env)
        poses = env.data.qpos.copy()
        snapshots = [
            (m.geom_contype.copy(), m.geom_conaffinity.copy())
            for m in (env.model, env._probe_model)
        ]

        def plans(parked):
            with patch.object(grasp, "_pull", wraps=grasp._pull) as pulls:
                bank = list(grasp.alternatives(env, 27542, parked=parked))
                return bank, pulls.call_count

        monkeypatch.setenv("SO101_SIMD", "0")
        monkeypatch.setenv("SHELF_VAMP_REFERENCE", "1")
        expected, before = plans(False)
        monkeypatch.setenv("SHELF_VAMP_REFERENCE", "0")
        monkeypatch.setenv("SO101_SIMD", "1")
        for audit in ("1", "0"):
            monkeypatch.setenv("SO101_SIMD_AUDIT", audit)
            stats(counts)
            start = tuple(counts)
            actual, after = plans(True)
            stats(counts)
            assert counts[0] - start[0] >= counts[1] - start[1] > 0
            assert 0 < after < before
            assert len(expected) == len(actual) == 35
            pulls = []
            for (a, cmd, s), (b, found, t) in zip(expected, actual, strict=True):
                assert (a, s) == (b, t)
                if cmd is None:
                    assert found is None
                else:
                    for x, y in zip(cmd, found, strict=True):
                        assert x.shape == y.shape and x.dtype == y.dtype
                        assert x.tobytes() == y.tobytes()
                    assert not any(np.shares_memory(q, found[1]) for q in pulls)
                    pulls.append(found[1])
            np.testing.assert_array_equal(env.data.qpos, poses)
            for m, masks in zip((env.model, env._probe_model), snapshots):
                np.testing.assert_array_equal(m.geom_contype, masks[0])
                np.testing.assert_array_equal(m.geom_conaffinity, masks[1])
    finally:
        problem.close()


def test_so101_dense_filter_refreshes_world_and_masks(monkeypatch):
    """A cached layout must not hide moved objects or an edited collision rule."""
    from shelf_search.robots.so101.runtime import entry
    from shelf_search.robots.so101.runtime.so101sim import side_primitives as sp
    from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET

    try:
        stats = so101_vamp._library().shelf_simd_stats_v1
    except (AttributeError, OSError):
        pytest.skip("requires joint SIMD build")
    problem = make_env(robot="so101", slot=2905, sweep_planning="lazy")
    try:
        env = problem.backend.env
        m = env._probe_model
        xy = env.env.cylinder_pose(TARGET)["pos"][:2]
        pick = sp.pick(env.model, env.geo, xy, env.open_value)
        root = env.data.qpos.copy()
        monkeypatch.setenv("SO101_KERNELS", "dense")
        monkeypatch.setenv("SO101_SIMD_AUDIT", "1")
        counts = (ct.c_size_t * 2)()
        stats.argtypes = [ct.POINTER(ct.c_size_t)]
        stats.restype = None

        def compare():
            monkeypatch.setenv("SO101_SIMD", "0")
            ref = entry._collision(env, pick)
            monkeypatch.setenv("SO101_SIMD", "1")
            stats(counts)
            initial = counts[1]
            assert entry._collision(env, pick) == ref
            stats(counts)
            return ref, counts[1] - initial

        hit, cleared = compare()
        assert hit is not None and cleared > 0
        grasp_clearance._park_grays(env)
        parked, _ = compare()
        assert parked != hit
        # A margin invalidates the zero-margin certificate, even if it is
        # applied on an object that is currently out of reach.
        floor = m.geom("floor").id
        m.geom_margin[floor] = 0.001
        assert compare() == (parked, 0)
        m.geom_margin[floor] = 0
        env.data.qpos[:] = root
        assert compare() == (hit, cleared)
    finally:
        problem.close()
