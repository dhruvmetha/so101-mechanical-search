"""Require exact three-way equality against the frozen lazy experiment."""

import json
import sys
from pathlib import Path

from experiments.lazy_profile.verify import pair as verify_pair


def pair(root, index, previous):
    a, b = verify_pair(root, index, previous, candidate="optimized", exact=True)
    assert a["stages"] == b["stages"] and a["flags"] == b["flags"]
    for r in (a, b):
        assert not r["counts"].get("proposal_path", 0)
    for k in (
        "rank",
        "sample",
        "attempt",
        "checked_strokes",
        "physics",
        "footprint",
        "attempt_entry",
        "attempt_path",
        "withdraw",
        "withdraw_retrieve",
        "attempt_grasp",
        "proposal_grasp",
        "grasps",
        "stroke",
        "plans",
        "pitch_ik",
    ):
        assert a["counts"].get(k, 0) == b["counts"].get(k, 0), (index, k)
    if root.name == "pilot":
        audit = json.loads((root / "audit" / f"{index}.json").read_text())
        assert audit["mode"] == "audit"
        for key in ("evidence", "outcome", "cpu", "node", "robot", "flags", "stages"):
            assert audit[key] == b[key], (index, key, "SIMD audit")
        assert b["counts"]["simd_lanes"] >= b["counts"]["simd_clear"] > 0
    return a, b


if __name__ == "__main__":
    root = Path(sys.argv[1])
    index = int(sys.argv[2])
    previous = json.loads(Path("history.json").read_text())[root.parent.name][
        root.name
    ][index]
    a, b = pair(root, index, previous)
    (root / "ok" / str(index)).write_text(str(a["cpu"]) + "\n")
