"""Paired validation on the same layouts. The new model can change dynamics."""

import hashlib
import json
import os
import sys
from pathlib import Path

from experiments.lazy_profile.verify import pair as verify_pair


def pair(root, index, previous):
    a, b = verify_pair(root, index, previous, candidate="optimized")
    x, y = a["details"], b["details"]
    assert x["model"] == "parked" and x["free"] == 14
    assert y["model"] == "active" and y["free"] == y["active"] == x["active"]
    assert y["floor_contacts"] == 0 and set(x["poses"]) == set(y["poses"])
    for row in (a, b):
        assert row["counts"]["simd_lanes"] >= row["counts"]["simd_clear"] > 0
        assert not row["counts"].get("proposal_path", 0)
    if root.name == "pilot":
        audit = json.loads((root / "audit" / f"{index}.json").read_text())
        for key in (
            "evidence",
            "outcome",
            "cpu",
            "node",
            "robot",
            "flags",
            "stages",
            "details",
        ):
            assert audit[key] == b[key], (index, key, "SIMD audit")
    return a, b


def cross_replay(index, source, reference):
    """If we lost a success, try the original frozen plan on the new model."""
    import numpy as np

    from shelf_search import make_env

    assert hashlib.sha256(source.read_bytes()).hexdigest() == reference["archive_sha"]
    with np.load(source, allow_pickle=False) as data:
        plan = [
            ((data[f"push{i}"], *map(int, data[f"phase{i}"])), None)
            for i in range(reference["depth"])
        ]
        plan[-1] = (plan[-1][0], (data["pick"], data["pull"]))
    problem = make_env(robot="so101", slot=reference["slot"], sweep_planning="lazy")
    try:
        assert problem.meta["cylinder_model"] == "active"
        path = source.parent.parent / "replayed.npz"
        result = problem.backend.replay(plan, path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["archive_sha"]
        return result
    finally:
        problem.close()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    index = int(sys.argv[2])
    previous = json.loads(Path("history.json").read_text())["so101"][root.name][index]
    a, b = pair(root, index, previous)
    cross = None
    if a["outcome"]["ok"] and not b["outcome"]["ok"]:
        source = Path(os.environ["WORK"]) / str(index) / "control" / "plan.npz"
        cross = cross_replay(index, source, a["outcome"])
    (root / "ok" / str(index)).write_text(
        json.dumps({"cpu": a["cpu"], "legacy_replay_on_active": cross})
    )
