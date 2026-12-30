"""Time cold paired runs and check intermediate evidence after search finishes."""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import trial

from shelf_search.robots.kuka import adapter, geometry, reuse, routes


def hash_arrays(arrays):
    h = hashlib.sha256()
    for a in arrays:
        data = np.ascontiguousarray(a, dtype=np.float64)
        h.update(str(data.shape).encode())
        h.update(data.data)
    return h.hexdigest()


def observe():
    """Retain immutable results for hashing outside the timed search."""
    seconds = Counter()
    paths, scans, strokes = [], [], []

    def time_call(owner, name, label, save=None):
        original = getattr(owner, name)

        def measured(*args, **kwargs):
            start = perf_counter()
            try:
                value = original(*args, **kwargs)
            finally:
                seconds[label] += perf_counter() - start
            if save:
                save(value)
            return value

        setattr(owner, name, measured)

    time_call(geometry, "_scan", "scan", scans.append)
    time_call(reuse, "_pick", "pick", paths.append)
    time_call(routes.Posture, "stroke", "stroke_path", paths.extend)
    time_call(adapter.KukaNode, "dependencies", "bank")

    def capture(result):
        record, mon = result
        if mon.initial is not None:
            strokes.append(
                (
                    record,
                    mon.achieved,
                    mon.successor.pose,
                    mon.successor.velocity,
                    mon.successor.warmstart,
                )
            )

    time_call(adapter, "execute", "execute_with_replay", capture)

    def finish():
        return {
            "commands": hash_arrays(rows for path in paths for _, rows in path),
            "blockers": trial.digest([hits for hits, _ in scans]),
            "discs": hash_arrays(
                discs if discs is not None else [] for _, discs in scans
            ),
            "outcomes": trial.digest([s[0] for s in strokes]),
            "states": hash_arrays(a for s in strokes for a in s[1:]),
            "n_strokes": len(strokes),
            "n_paths": len(paths),
            "n_scans": len(scans),
        }

    return seconds, finish


def evaluate(slot, mode):
    assert (mode == "native") == bool(os.environ.get("KUKA_KERNELS"))
    dest = Path("result")
    seconds, finish = observe()
    trial.evaluate(slot, 394, mode, dest)
    r = json.loads((dest / f"{slot}-394-{mode}.json").read_text())
    evidence = finish()
    assert evidence["n_strokes"] == r["calls"] and evidence["n_scans"] > 0
    (dest / f"{mode}.json").write_text(
        json.dumps(
            {"record": r, "evidence": evidence, "seconds": seconds}, allow_nan=False
        )
    )


def compare(slot, out):
    base, fast = [
        json.loads(Path(f"result/{name}.json").read_text())
        for name in ("base", "native")
    ]
    old = json.loads(
        (out.parent / "rank52" / "progress" / f"{slot}-394-near.json").read_text()
    )
    timing = {"search_s", "replay_s", "stroke_s", "proposal_s"}
    different = []
    for k in old.keys() - timing - {"mode", "job"}:
        if old[k] != base["record"][k]:
            different.append("history/" + k)
        if fast["record"][k] != base["record"][k]:
            different.append(k)
    for k in base["evidence"]:
        if base["evidence"][k] != fast["evidence"][k]:
            different.append(k)
    comparison = {"base": base, "native": fast, "different": sorted(different)}
    target = out / "pairs" / f"{slot}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(comparison, allow_nan=False))
    tmp.replace(target)
    if different:
        raise RuntimeError(f"{slot} disagreement: {different}")
    print("paired", slot, base["seconds"], fast["seconds"])


if __name__ == "__main__":
    slot = int(sys.argv[1])
    if sys.argv[2] == "check":
        compare(slot, Path(sys.argv[3]))
    else:
        evaluate(slot, sys.argv[2])
