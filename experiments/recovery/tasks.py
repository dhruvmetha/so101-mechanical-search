"""Freeze a failure cohort and assign independent proposal banks."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path


def cohort(summary):
    with summary.open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == len({r["slot"] for r in rows}) == 320
    assert Counter(r["new"] for r in rows) == {
        "no plan": 73,
        "replay failure": 31,
        "verified": 216,
    }
    return [
        {
            "slot": int(r["slot"]),
            "blockers": int(r["blockers"]),
            "original": r["new"],
            "previous": r["old_archive_sha"]
            if r["old_plan_replay"] == "True"
            else None,
        }
        for r in rows
        if r["new"] != "verified"
    ]


def trial(
    scene,
    seed,
    method="aware192",
    traversal="beam",
    controlled=True,
    budget=64,
    retrieval=None,
):
    return {
        "slot": scene["slot"],
        "blockers": scene["blockers"],
        "seed": seed,
        "retrieval": retrieval,
        "search": {
            "method": method,
            "traversal": traversal,
            "controlled": controlled,
            "budget": budget,
            "width": 3,
            "depth": 3,
        },
    }


def panel(scenes):
    for i in range(24):
        method = (
            "aware192",
            "geometry192",
            "diverse192",
            "feedback192",
            "aware192",
            "blocker",
            "aware192",
            "cylinder",
        )[i % 8]
        for scene in scenes:
            yield trial(
                scene,
                62000 + i,
                method,
                ("beam", "dfs", "uct")[i // 8],
                controlled=(i % 8 < 4),
            )


def save(root, name, tasks):
    folder = root / name
    folder.mkdir(exist_ok=True)
    (folder / "tasks.json").write_text(json.dumps(list(tasks), indent=1))


def extra(scenes):
    """Add independent banks on just the layouts with no verified plan."""
    for i in range(64):
        method = (
            "aware192",
            "geometry192",
            "diverse192",
            "feedback192",
            "aware192",
            "blocker",
            "cylinder",
            "aware192",
        )[i % 8]
        for s in scenes:
            yield trial(
                s,
                62200 + i,
                method,
                ("beam", "dfs", "uct", "bfs")[(i // 8) % 4],
                controlled=(i < 32),
                budget=64,
                retrieval=("max_clearance" if i % 4 == 0 else "first")
                if i % 4 in (0, 1)
                else None,
            )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    scenes = json.loads(Path(__file__).with_name("cohort.json").read_text())
    if len(sys.argv) > 2:
        with Path(sys.argv[2]).open() as stream:
            ledger = list(csv.DictReader(stream))
        assert len(ledger) == 104
        assert {int(r["slot"]) for r in ledger} == {s["slot"] for s in scenes}
        missing = {int(r["slot"]) for r in ledger if not r["archive"]}
        save(root, "extra", extra([s for s in scenes if s["slot"] in missing]))
        sys.exit(0)
    (root / "cohort.json").write_text(json.dumps(scenes, indent=1))
    prior = [
        dict(trial(s, 2311, budget=32), legacy_sha=s["previous"])
        for s in scenes
        if s["previous"]
    ]
    assert len(prior) == 13
    save(root, "prior", prior)
    pool = list(panel(scenes))
    save(root, "broad", pool)
    hard = next(
        i
        for i, s in enumerate(scenes)
        if s["blockers"] == 4 and s["original"] == "no plan" and not s["previous"]
    )
    save(
        root,
        "pilot",
        [prior[0], pool[hard], pool[3 * 104 + hard], pool[2 * 104 + hard]],
    )
    grasps = [
        trial(s, 62100 + i, budget=32, retrieval=method)
        for i, method in enumerate(("first", "max_clearance"))
        for s in scenes
    ]
    save(root, "grasps", grasps)
    save(root, "testgrasp", [grasps[i] for i in (0, 6, 104, 110)])
