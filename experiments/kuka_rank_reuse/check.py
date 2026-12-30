"""Validate independent replays and distinguish rank changes from audit failures."""

import json
import math
import sys
from pathlib import Path

TIMES = ("search_s", "proposal_s", "stroke_s", "replay_s")


def compare(slot):
    def read(mode, directory="records"):
        return json.loads(
            (Path(directory) / str(slot) / f"{slot}-394-{mode}.json").read_text()
        )

    prior = read("fast", "../v3/records")
    strict, near, audit = (read(k) for k in ("strict", "near", "audit"))
    for r in (strict, near, audit):
        assert r["slot"] == slot and r["index"] == 394
        assert r["layout_sha"] == prior["layout_sha"]
        assert all(math.isfinite(r[k]) and r[k] >= 0 for k in TIMES)
    assert not strict["native"]["near_footprint_hits"]
    if slot == 1109:
        assert near["native"]["near_footprint_hits"] > 0
    keys = strict.keys() - {*TIMES, "job", "mode", "native"}
    for k in keys:
        assert strict[k] == prior[k], ("history", k)
        assert near[k] == audit[k], ("audit", k)
    assert near["native"] == audit["native"]
    result = {
        "slot": slot,
        "blockers": near["blockers"],
        "decisions_changed": int(strict["decision_sha"] != near["decision_sha"]),
        "plan_changed": int(strict["archive"] != near["archive"]),
        "replay_changed": int(strict["replay_sha"] != near["replay_sha"]),
    }
    for row in (strict, near):
        result.update(
            {
                row["mode"] + "_" + k: row[k]
                for k in (*TIMES, "calls", "plans", "verified", "depth")
            }
        )
    result.update(near["native"])
    return result


if __name__ == "__main__":
    print(json.dumps(compare(int(sys.argv[1]))))
