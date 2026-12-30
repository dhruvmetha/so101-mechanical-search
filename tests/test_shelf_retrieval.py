"""SO-101 retrieval gates, physical distance checks and terminal accounting."""

import json
import random
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest

from shelf_search import Shelf, make_env, run
from shelf_search.actions import DirectPlan
from shelf_search.evaluation.records import record, summarize
from shelf_search.planners import native
from shelf_search.robots.so101.runtime import clearance, grasp, retrieval, selection


def stub(success):
    def replay(plan, path):
        assert isinstance(plan, DirectPlan)
        path.write_bytes(b"archive")
        return {"ok": success, "flags": [] if success else ["slip"], "steps": 12}

    return Shelf(
        SimpleNamespace(
            meta={"robot": "so101", "slot": 0, "blockers": 1, "retrieval": "first"},
            root=0,
            restore=Mock(),
            node=Mock(side_effect=AssertionError("generated sweeps")),
            replay=Mock(side_effect=replay),
            direct=Mock(return_value=(("pick", "pull"), {"seconds": 0.01})),
        ),
        "test",
        7,
    )


@pytest.mark.parametrize("method", ["phis_native", "phim", "i_m4m"])
@pytest.mark.parametrize("success", [False, True])
def test_direct_stops_before_proposals_and_replays_once(method, success):
    p = stub(success)
    rng = random.getstate(), np.random.get_state()
    r = run(p, method)
    assert r["direct"] and r["attempts"] == []
    assert r["depth"] == r["calls"] == r["steps"] == 0
    assert r["ok"] is success and r["replays"] == 1
    assert r["retrieval_seconds"] == 0.01
    p.backend.replay.assert_called_once()
    with pytest.raises(RuntimeError):
        p.replay(None, "unused")
    assert p.snapshot() == p.root and rng[0] == random.getstate()
    np.testing.assert_equal(rng[1], np.random.get_state())
    row = record(dict(json.loads(json.dumps(r)), index=0, stroke_seconds=0))
    assert row["direct"] == row["plans"] == 1
    assert summarize([row])["replay_failures"] == int(not success)
    with pytest.raises(ValueError):
        record(dict(r, direct=False, index=0, stroke_seconds=0))
    with pytest.raises(ValueError):
        record(dict(r, robot="kuka_iiwa14_robotiq3f", index=0, stroke_seconds=0))


def test_timeout_before_and_during_root_geometry():
    p = stub(True)
    r = run(p, "phim", timeout=0)
    p.backend.direct.assert_not_called()
    assert r["timeout"] and not r["replays"] and not r["direct"]
    now = [0.0]

    def slow():
        now[0] += 2
        return ("pick", "pull"), {"seconds": 2}

    p.backend.direct.side_effect = slow
    with patch.object(native, "clock", lambda: now[0]):
        r = run(p, "i_m4m", timeout=1)
    assert r["timeout"] and r["late_goal"] and not r["direct"]
    assert not r["replays"] and not r["calls"] and r["retrieval_seconds"] == 2
    p.backend.replay.assert_not_called()


def test_ranks_ties_and_floor():
    rows = [
        {"status": "carry_incomplete"},
        *[
            {"name": str(i), "status": "feasible", "clearance_m": m}
            for i, m in enumerate([0.0001, 0.002, 0.002])
        ],
    ]
    assert selection.choose(rows, "first") is rows[1]
    assert selection.choose(rows, "first", 0.002) is rows[2]
    assert selection.choose(rows, "max_clearance") is rows[2]
    assert selection.choose(rows, "max_clearance", 0.003) is None
    for bad in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            selection.Policy("first", bad)
    with pytest.raises(ValueError):
        make_env(robot="so101", slot=1604, min_clearance_m=0.001)
    with pytest.raises(ValueError):
        make_env(robot="kuka_iiwa14_robotiq3f", slot=1604, retrieval="first")


def test_nominal_extraction_failure_falls_through_only_on_opt_in():
    fail = {"reason": "incomplete", "status": "rejected", "carry": {}}
    grid = [(SimpleNamespace(name="variant"), ("pick", "pull"), "accepted")]
    with (
        patch.object(selection.approach, "plan", return_value=(None, fail)),
        patch.object(grasp, "alternatives", return_value=grid) as alternatives,
        patch.object(
            clearance,
            "validate",
            return_value={"status": "feasible", "clearance_m": 0.001},
        ),
    ):
        assert retrieval.multi_grasp(None, 3) == (None, fail)
        alternatives.assert_not_called()
        cmd, detail = selection.Policy("first")(None, 3)
        assert cmd == ("pick", "pull") and detail["choice"] == "variant"
        assert detail["attempts"][0]["status"] == "carry_incomplete"
        assert (
            selection.Policy("first", 0.01)(None, 3)[1]["status"] == "below_clearance"
        )


def test_missing_nominal_ik_does_not_suppress_solvable_grid():
    p = make_env(robot="so101", slot=2276)
    try:
        with (
            patch.object(grasp.sp, "pick", side_effect=grasp.Unreachable("pick")),
            patch.object(grasp.sp, "pull", side_effect=grasp.Unreachable("pull")),
            patch.object(grasp, "plan", return_value=(None, "checked")) as plan,
        ):
            env = p.backend.env
            assert list(grasp.alternatives(env, 0)) == []
            rows = list(grasp.alternatives(env, 0, recover_ik=True))
            assert len(rows) == 35
            assert any(call.args[3] is not None for call in plan.call_args_list)
    finally:
        p.close()


def test_true_positive_geometry_distance_without_contacts():
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="box" size=".01 .01 .01"/>
        <geom type="box" size=".01 .01 .01" pos=".022 .023 0"/>
        <geom type="cylinder" size=".01 .01" pos=".021 0 0"/>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_fwdPosition(m, d)
    assert d.ncon == 0
    expected = np.hypot(0.002, 0.003)
    with patch.object(mujoco, "mj_geomDistance", return_value=0.0):
        assert clearance._nearest(m, d, np.array([[0], [1]]), 0.1)[0] == pytest.approx(
            expected
        )
    dist, pair = clearance._nearest(m, d, np.array([[0, 0], [1, 2]]), 0.1)
    assert pair == [0, 2] and dist == pytest.approx(0.001, abs=1e-6)


def test_real_direct_archive_and_held_red_collision(tmp_path):
    from shelf_search.robots.so101.runtime import carry, fixture
    from shelf_search.robots.so101.runtime.common import retrieval_check
    from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET

    p = make_env(robot="so101", slot=2276, retrieval="first")
    try:
        env = p.backend.env
        root = fixture.root_state(env)
        path = tmp_path / "direct.npz"
        with patch.object(p.backend, "replay", wraps=p.backend.replay) as replay:
            r = run(p, "phim", archive=path)
            replay.assert_called_once()
        fixture.check_root(env, root)
        assert r["direct"] and r["ok"] and r["replay"]["steps"] > 0
        assert r["calls"] == r["steps"] == r["depth"] == 0
        assert 0 < r["root_retrieval"]["clearance_m"] < 0.01
        plan = replay.call_args.args[0]
        with np.load(path, allow_pickle=False) as f:
            assert set(f.files) == {"pick", "pull"}
            np.testing.assert_array_equal(f["pick"], plan.pick)
            np.testing.assert_array_equal(f["pull"], plan.pull)

        held = grasp.held_transform(env, plan.pick[-1])
        assert carry.check(env, plan.pull, held)[0]
        # Put a gray below the final payload, away from the arm. It
        # intersects only the last few mm of red, not its initial pose.
        with retrieval_check.simulation_copy(env):
            inner = env.env
            gray = next(iter(inner.grays))
            idx = inner._qadr[gray]
            _, body, offset, _, _ = held
            d = mujoco.MjData(env.model)
            d.qpos[inner._qpos_adr] = clearance.units.to_rad(
                plan.pull[-1], inner._gripper_range
            )
            mujoco.mj_kinematics(env.model, d)
            end = d.xpos[body] + d.xmat[body].reshape(3, 3) @ offset
            env.data.qpos[idx : idx + 3] = end - [0, 0, 0.048]
            ok, reason = carry.check(env, plan.pull, held)
            assert not ok and reason["reason"] == "red_collision"
            assert TARGET in reason["pair"] and gray in reason["pair"]
            assert reason["frame"] > 0
    finally:
        p.close()


def test_floor_refusal_continues_search_and_preserves_budget():
    from shelf_search import Action, Edge

    p = stub(False)

    def check():
        with (
            patch.object(
                selection, "candidates", return_value=[("original", (1, 2), "accepted")]
            ),
            patch.object(
                clearance,
                "validate",
                return_value={"status": "feasible", "clearance_m": 0.001},
            ),
        ):
            return selection.Policy("first", 0.002)(None, 0)

    p.backend.direct = check
    step = Action("gray", (0.0, 0.0), (0.5, 0.5))

    def attempt(*args):
        _, detail = check()
        return Edge(
            1,
            "grasp_blocked",
            command="sweep",
            successor=1,
            info={"steps": 3, "retrieval_plan": detail},
        )

    p.backend.node = lambda state: SimpleNamespace(
        metrics={},
        floor=(0, 1, 0, 1),
        positions={},
        blockers=(),
        sample=None,
        wall=None,
        order=None,
        feedback=None,
        dependencies=None,
        historical=None,
        attempt=attempt,
        generate=lambda label: [step] if state == 0 else [],
    )
    r = run(p, "phis_native", budget=1, depth=2)
    assert r["root_retrieval"]["status"] == "below_clearance"
    assert r["calls"] == 1 and r["attempts"][0][-1]["successor"]
    assert r["retrieval_seconds"] >= r["root_retrieval"]["seconds"]
    assert r["depth"] == r["replays"] == 0 and not r["direct"]
    assert not r["ok"] and "archive_sha" not in r
    p.backend.replay.assert_not_called()


def test_nearly_axial_cylinder_support_and_payload_obstacle():
    from shelf_search.robots.so101.runtime import convex

    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="box" size=".01 .01 .01" pos=".011 .005 .0351"/>
        <geom type="cylinder" size=".0225 .025"/>
        <geom type="cylinder" size=".0225 .025" pos=".0454 0 0"/>
        <geom type="cylinder" size=".0225 .025" pos="-.044 0 0"/>
        </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    assert convex.distance(m, d, 0, 1) == pytest.approx(0.0001, abs=1e-9)
    assert convex.distance(m, d, 1, 2) == pytest.approx(0.0004, abs=1e-9)
    assert convex.distance(m, d, 1, 3) == 0


def test_real_post_withdrawal_gate_preserves_branch():
    from shelf_search.robots.so101.runtime import fixture

    p = make_env(robot="so101", slot=1604, retrieval="first", min_clearance_m=1.0)
    try:
        env = p.backend.env
        root = fixture.root_state(env)
        step = p.sample("blocker", 1)
        edge = p.node(p.root).attempt(step)
        assert edge.cost == 1 and edge.info["settled"]
        assert edge.successor is not None and not edge.goal
        assert edge.info["exit_plan"]["status"] in {"clear", "repaired"}
        assert len(edge.info["retrieval_plan"]["attempts"]) == 36
        assert p.fingerprint(edge.successor) != p.fingerprint(p.root)
        fixture.check_root(env, root)
        p.restore(edge.successor)
        assert env.data.time > root[2]
        p.restore(p.root)
        fixture.check_root(env, root)
    finally:
        p.close()
