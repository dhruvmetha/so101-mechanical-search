"""The accelerated ranker must see the same grays and projected volumes."""

from dataclasses import replace

import numpy as np
import pytest

from shelf_search.robots.kuka import geometry, routes, vamp
from shelf_search.robots.kuka.adapter import Kuka
from shelf_search.robots.kuka.model import Refusal


def test_native_selection_is_explicit(monkeypatch):
    monkeypatch.delenv("KUKA_KERNELS", raising=False)
    assert not vamp.kernel_enabled("scan")
    monkeypatch.setenv("KUKA_KERNELS", "scan,trajectory")
    assert vamp.kernel_enabled("scan") and vamp.kernel_enabled("trajectory")
    assert not vamp.kernel_enabled("stroke")
    monkeypatch.setenv("KUKA_KERNELS", "scna")
    with pytest.raises(ValueError, match="scna"):
        vamp.kernel_enabled("scan")


@pytest.fixture
def robot(monkeypatch):
    monkeypatch.delenv("KUKA_KERNELS", raising=False)
    try:
        lib = vamp._library()
    except OSError:
        pytest.skip("build KUKA native kernels")
    if not hasattr(lib, "iiwa_scan_v1"):
        pytest.skip("rebuild KUKA native kernels")
    return Kuka(0, fixture="kuka_wide")


def scan(robot, state, plan, project):
    probe = routes.Checks(robot.m, robot.s, state, 0)
    arm = np.array(geometry.bodies(probe))
    gray = {robot.m.geom("o1").id}
    return geometry._scan(probe, plan, arm, gray, project)


@pytest.mark.parametrize("project", [True, False])
def test_scan_keeps_contacts_and_projection_after_gray_moves(
    robot, monkeypatch, project
):
    _, plan = next(routes.grasps(robot.s, robot.xy))
    moved = replace(robot.root, pose=robot.root.pose.copy())
    moved.xy[1, 0] = 3.0
    for state, names in [(robot.root, ["o1"]), (moved, [])]:
        monkeypatch.delenv("KUKA_KERNELS", raising=False)
        hits, discs = scan(robot, state, plan, project)
        assert hits == names
        monkeypatch.setenv("KUKA_KERNELS", "scan")
        actual, projected = scan(robot, state, plan, project)
        assert actual == names
        if project:
            assert np.asarray(projected).tobytes() == np.asarray(discs).tobytes()
        else:
            assert projected is None


def test_unprojected_interior_frame_is_checked(robot, monkeypatch):
    _, plan = next(routes.grasps(robot.s, robot.xy))
    plan[0][1][1, 0] = np.nan
    monkeypatch.setenv("KUKA_KERNELS", "scan")
    with pytest.raises(Refusal, match="joint_limit"):
        scan(robot, robot.root, plan, True)


def test_scan_does_not_build_full_dynamics_for_every_pose(robot, monkeypatch):
    _, plan = next(routes.grasps(robot.s, robot.xy))
    monkeypatch.setenv("KUKA_KERNELS", "scan")
    # Count expensive full position evaluations while retaining the real function.
    original = geometry.mj.mj_fwdPosition
    calls = []

    def counted(m, d):
        calls.append(d.time)
        return original(m, d)

    monkeypatch.setattr(geometry.mj, "mj_fwdPosition", counted)
    hits, _ = scan(robot, robot.root, plan, False)
    assert hits == ["o1"]
    assert len(calls) <= 1


def test_tilted_and_tangent_grays_match_exact_contact_per_pose(robot):
    """Compare single frames so a later contact cannot hide a missed one."""
    from shelf_search.robots.kuka.vamp.scan import Blockers

    _, plan = next(routes.grasps(robot.s, robot.xy))
    probe = routes.Checks(robot.m, robot.s, robot.root, 0)
    arm = geometry.bodies(probe)
    gray = robot.m.geom("o1").id
    payload = probe.attachment(plan[3][1][-1])
    scan_path = Blockers(probe, arm, {gray}, payload)
    rng = np.random.default_rng(56)
    empty_pos = np.empty((0, len(arm), 3))
    empty_rot = np.empty((0, len(arm), 9))
    outcomes = set()
    for i in range(256):
        held = bool(i % 2)
        rows = plan[5 if held else 1][1]
        q = routes.joints(rows[rng.integers(len(rows))])
        if held:
            q[7:] = [probe.q, -probe.q] * 3
        d = probe.forward(q, payload if held else None)
        center = d.geom_xpos[robot.m.geom(("o0", "A3", "B2", "C3")[i // 2 % 4]).id]
        angle = rng.uniform(-np.pi, np.pi)
        radius = rng.choice(
            [2 * robot.s.r + rng.uniform(-1e-6, 1e-6), rng.uniform(0.02, 0.11)]
        )
        tilt = rng.uniform(-0.18, 0.18) if i % 3 else 0.0
        d.qpos[20:23] = center + radius * np.array([np.cos(angle), np.sin(angle), 0])
        d.qpos[23:27] = [np.cos(tilt), 0, np.sin(tilt), 0]
        geometry.mj.mj_fwdPosition(robot.m, d)
        hit = any(
            (a == gray and b in arm) or (b == gray and a in arm)
            for a, b in d.contact.geom
        )
        outcomes.add(hit)
        scan_path.hits.fill(0)
        scan_path.phase(q[None], held, empty_pos, empty_rot)
        assert bool(scan_path.hits[gray]) == hit, i
    assert outcomes == {False, True}
