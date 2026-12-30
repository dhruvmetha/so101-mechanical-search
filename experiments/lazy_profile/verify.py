"""A lazy proposal can change SO-101 choices. Freeze layouts and the replay contract."""

import json
import sys
from pathlib import Path


def pair(root, index, previous, *, candidate="lazy", exact=False):
    robot = root.parent.name
    a, b = [
        json.loads((root / m / f"{index}.json").read_text())
        for m in ("control", candidate)
    ]
    for key in ("cpu", "node", "robot"):
        assert a[key] == b[key], (index, key)
    assert a["robot"] == robot and len(a["cpu"]) == 1
    assert a["mode"] == "control" and b["mode"] == candidate
    for key in ("slot", "blockers"):
        assert a["outcome"][key] == b["outcome"][key], (index, key)
    assert a["evidence"]["layout"] == b["evidence"]["layout"]
    for key in ("outcome", "evidence"):
        assert a[key] == previous[key], (
            index,
            key,
            "reference drift",
            a[key],
            previous[key],
        )
        if exact or robot == "kuka":
            assert a[key] == b[key], (index, key, "candidate changed", a[key], b[key])
    for r in (a, b):
        c, o, t = r["counts"], r["outcome"], r["seconds"]
        assert (
            c.get("physics", 0) == o["steps"]
            and c.get("checked_strokes", 0) == o["calls"] <= 32
        )
        assert c.get("attempt", 0) >= o["calls"] and c["sample"] == c["rank"] > 0
        assert (
            c.get("attempt_path", 0) >= o["calls"]
            and c.get("attempt_entry", 0) >= o["calls"]
        )
        assert (
            0
            <= t.get("physics", 0)
            <= t.get("stroke", 0)
            <= t.get("attempt", 0)
            <= t["search"]
        )
        assert 0 <= o["depth"] <= 3 and bool(o["depth"]) == bool(o["replays"]) == bool(
            o["archive_sha"]
        )
        assert not o["ok"] or (o["replays"] == 1 and not r["flags"])
    assert not b["counts"].get("proposal_path", 0)
    return a, b


if __name__ == "__main__":
    root = Path(sys.argv[1])
    index = int(sys.argv[2])
    previous = json.loads(Path("history.json").read_text())[root.parent.name][
        root.name
    ][index]
    a, b = pair(root, index, previous)
    (root / "ok" / str(index)).write_text(str(a["cpu"]) + "\n")
