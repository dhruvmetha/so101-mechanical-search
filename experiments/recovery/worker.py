"""Run one independent SO-101 search and recheck successful archives from reset."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from shelf_search import make_env, run
from shelf_search.actions import DirectPlan


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(path, slot, depth):
    with np.load(path, allow_pickle=False) as arrays:
        terminal = arrays["pick"], arrays["pull"]
        plan = [
            ((arrays[f"push{i}"], *map(int, arrays[f"phase{i}"])), None)
            for i in range(depth)
        ]
        if plan:
            plan[-1] = (plan[-1][0], terminal)
        else:
            plan = DirectPlan(*terminal)
    problem = make_env(robot="so101", slot=slot, sweep_planning="lazy")
    try:
        assert problem.meta["cylinder_model"] == "active"
        copy = path.with_name("audit.npz")
        result = problem.replay(plan, copy)
        assert sha(copy) == sha(path)
        return result
    finally:
        problem.close()


def search(task, archive):
    slot = task["slot"]
    legacy = task.get("legacy_sha")
    problem = make_env(
        robot="so101",
        slot=slot,
        seed=task["seed"],
        sweep_planning="lazy",
        fixture="fresh33_parked" if legacy else "fresh33",
        retrieval=task.get("retrieval"),
    )
    try:
        assert problem.meta["blockers"] == task["blockers"]
        assert problem.meta["cylinder_model"] == ("parked" if legacy else "active")
        result = run(problem, archive=archive, **task["search"])
        record = {
            k: result[k]
            for k in (
                "slot",
                "calls",
                "steps",
                "replays",
                "depth",
                "search_seconds",
                "replay_seconds",
            )
        }
        record["first"] = result.get("replay")
        assert result["calls"] <= task["search"]["budget"]
        assert result["replays"] == int(archive.exists())
        assert 0 <= result["depth"] <= 3
        if legacy:
            assert result["ok"] and result["archive_sha"] == legacy
    finally:
        problem.close()
    if result["ok"]:
        record["sha"] = sha(archive)
        assert record["sha"] == result["archive_sha"]
        record["audit"] = replay(archive, slot, result["depth"])
        assert record["audit"]["ok"] and not record["audit"]["flags"], record
    return record


def main(folder, index):
    task = json.loads((folder / "tasks.json").read_text())[index]
    dest = folder / f"{index}.json"
    if dest.exists():
        assert json.loads(dest.read_text())["task"] == task
        return
    start = perf_counter()
    print("start", index, task, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "plan.npz"
        data = search(task, archive)
        if data.get("audit"):
            target = folder / f"{index}.npz"
            target.write_bytes(archive.read_bytes())
            assert sha(target) == data["sha"]
        data.update(task=task, elapsed=perf_counter() - start)
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(data, allow_nan=False))
        temp.replace(dest)
        print(
            "done",
            index,
            data["calls"],
            bool(data.get("audit")),
            data["elapsed"],
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
