"""Storage lifetime tests across both robot adapters."""

from types import SimpleNamespace

import numpy as np
import pytest

from shelf_search import make_env
from shelf_search.proposals.registry import Config
from shelf_search.robots.so101.runtime.common import retrieval_check
from shelf_search.robots.workspace import Buffers, SearchStorage, scratch
from shelf_search.search.tree import Search


def test_reuse_grow_zero_and_replace_model():
    holder, model = SimpleNamespace(), object()
    work = scratch(holder, "_test", model, Buffers)
    a = work.array("m", (3, 5))
    a.fill(7)
    assert scratch(holder, "_test", model, Buffers) is work
    b = work.array("m", (2, 3), clear=True)
    assert np.shares_memory(a, b) and not b.any() and b.flags.c_contiguous
    assert work.array("m", (1, 16)).size == 16 and work.growths == 2
    with pytest.raises(TypeError):
        work.array("m", 1, np.int32)
    with pytest.raises(ValueError):
        work.array("m", (1, -1))
    assert scratch(holder, "_test", object(), Buffers) is not work


def test_preallocated_tree_and_distinct_banks():
    cfg = Config("aware192", 1, depth=3, budget=32)
    search = Search(0, cfg, True, None)
    assert search._arena.capacity == 33
    workspace = SearchStorage(object)
    workspace.begin(cfg.budget)
    pool = workspace.bank(192)
    pool[0] = "first"
    other = workspace.bank(192)
    assert pool is not other and other[0] is None
    storage = [workspace.snapshot() for _ in range(cfg.budget + 1)]
    assert len(set(storage)) == cfg.budget + 1
    workspace.begin(32)
    assert workspace.snapshot() is storage[0]


@pytest.mark.parametrize("robot", ["so101", "kuka_iiwa14_robotiq3f"])
def test_epoch_and_snapshot_isolation(robot):
    env = make_env(robot=robot, slot=1604)
    try:
        env.reserve_search(2)
        backend = env.backend
        old = env.snapshot()
        storage = backend.storage
        first, second = storage.snapshot(), storage.snapshot()
        if robot == "so101":
            with retrieval_check.simulation_copy(backend.env):
                d = backend.env.data
                first_state = retrieval_check.snapshot(backend.env, first)
                d.qacc_warmstart[:] = 2.0
                with retrieval_check.simulation_copy(backend.env):
                    d.qacc_warmstart[:] = 3.0
                assert np.all(d.qacc_warmstart == 2.0)
                next_state = retrieval_check.snapshot(backend.env, second)
        else:
            first_state, next_state = first, second
            for state in (first, second):
                for name in ("pose", "velocity", "warmstart"):
                    getattr(state, name)[:] = getattr(backend.root, name)
            second.warmstart[:] = 2.0
        assert backend.fingerprint(first_state) == env.fingerprint(old)
        assert backend.fingerprint(next_state) != env.fingerprint(old)
        child = env._save(next_state)
        with pytest.raises(RuntimeError):
            env.reserve_search(2)
        env.reset()
        with pytest.raises(ValueError):
            env.restore(child)
        env.reserve_search(2)
        assert storage.snapshot() is first
    finally:
        env.close()
