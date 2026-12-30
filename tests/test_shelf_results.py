"""Small ledgers for testing the published denominator and replay accounting."""

import pytest
from shelf_search.evaluation.records import record, summarize


def trial():
    return dict(
        robot="kuka_iiwa14_robotiq3f",
        slot=1604,
        index=0,
        method="access192",
        traversal="beam",
        max_depth=1,
        controlled=False,
        budget=32,
        seed=2311,
        calls=1,
        steps=5,
        replays=1,
        depth=1,
        ok=False,
        blockers=1,
        replay=dict(ok=False, flags=["slip"], steps=20),
        search_seconds=3.0,
        replay_seconds=4.0,
        stroke_seconds=2.0,
        proposal_s=0.5,
        attempts=[
            [1, 0, 0, "entry", dict(steps=0)],
            [1, 0, 1, "goal", dict(steps=5, stroke_hit=True)],
        ],
    )


def test_includes_no_plan_and_slip_in_denominator():
    row = record(trial())
    other = dict(
        trial(),
        slot=2569,
        attempts=[],
        steps=0,
        calls=0,
        depth=0,
        replays=0,
        replay_seconds=0.0,
        stroke_seconds=0.0,
    )
    del other["replay"]
    result = summarize([row, record(other)])
    assert result["trials"] == 2 and result["plans"] == 1
    assert result["verified"] == 0 and result["mean_calls"] == 0.5
    assert result["mean_search_s"] == 3.0 and result["mean_replay_s"] == 2.0
    assert result["entry"] == 1 and result["replay_failures"] == 1


def test_refuses_false_success_duplicate_and_free_physics():
    with pytest.raises(ValueError):
        record(dict(trial(), ok=True))
    with pytest.raises(ValueError):
        record(dict(trial(), calls=0))
    with pytest.raises(ValueError):
        summarize([record(trial()), record(trial())])


def test_missing_scene_prevents_full_report():
    from shelf_search.evaluation.records import grouped

    row = record(trial())
    with pytest.raises(ValueError):
        grouped([row], {1604, 2569}, {0})
    scores = grouped([row], {1604}, {0})
    assert {(s["group"], s["trials"]) for s in scores} == {("all", 1), ("1", 1)}


@pytest.mark.parametrize("robot", ["so101", "kuka_iiwa14_robotiq3f"])
def test_full_manifest_covers_both_panels_with_identical_design(robot):
    from shelf_search.benchmark import design, full_panel, panel

    counts = dict.fromkeys(panel(robot), 0)
    rows = design()
    for name, slot, index, budget in full_panel(robot):
        assert name == robot and counts[slot] == index
        assert budget == int(rows[index]["budget"]) == 32
        counts[slot] += 1
    assert len(counts) == 320 and set(counts.values()) == {600}
