"""Time Study 54 operations including the native MuJoCo loop and validate each repeat."""

import ctypes as ct
import json
import os
import sys
from pathlib import Path

import paired
import trial
from measure import Profile

from shelf_search.robots.kuka import ranking, vamp
from shelf_search.robots.kuka.candidates import Candidates
from shelf_search.robots.kuka.vamp.scan import Blockers


class Timer(ct.Structure):
    _fields_ = [("calls", ct.c_uint64), ("nanoseconds", ct.c_uint64)]


def timers():
    read = vamp._library().iiwa_read_timers
    read.argtypes = [ct.POINTER(Timer)]
    read.restype = None
    values = (Timer * 3)()
    read(values)
    return values


def observe_banks():
    """Keep even unexecuted proposals for exact paired comparisons after timing."""
    banks = []
    original = ranking.Ranking.order

    def order(self, mode, steps, paths):
        ids = original(self, mode, steps, paths)
        banks.append((mode, steps, ids))
        return ids

    ranking.Ranking.order = order
    return banks


def measure(slot, out, variant=None):
    if variant:
        # Amarel can return the step's entire cpuset even with --cpu-bind=cores.
        # This job runs exactly one rank per allocated CPU on a single node.
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) > 1:
            assert len(cpus) == int(os.environ["SLURM_NTASKS"]), cpus
            os.sched_setaffinity(0, {cpus[int(os.environ["SLURM_LOCALID"])]})
        assert len(os.sched_getaffinity(0)) == 1
    accelerated = variant is not None and Path(variant).name == "optimized"
    expected = "scan,stroke,trajectory" + (",sample,rank" if accelerated else "")
    assert os.environ["KUKA_KERNELS"] == expected
    banks = observe_banks() if variant else []
    profile = Profile()
    profile.install()
    profile.wrap(Blockers, "phase", "phase")
    if accelerated:
        from shelf_search.robots.kuka.vamp import ranking as native_ranking
        from shelf_search.robots.kuka.vamp.sampling import Sampler

        profile.wrap(Sampler, "sweeps", "distance")
        profile.wrap(native_ranking, "order", "native_rank")
        assert hasattr(vamp._library(), "iiwa_dense_v2")
        assert os.environ["KUKA_DENSE_REUSE"] == "1"
    else:
        profile.wrap(Candidates, "distance", "distance")
    _, finish = paired.observe()
    timers()
    trial.evaluate(slot, 394, "native", Path("result"))
    native = timers()
    row = json.loads(Path(f"result/{slot}-394-native.json").read_text())
    reference = json.loads(
        (out.parent / "native54v1" / "pairs" / f"{slot}.json").read_text()
    )
    assert not reference["different"]
    old = reference["native"]["record"]
    timing = {"search_s", "proposal_s", "stroke_s", "replay_s"}
    for key in old.keys() - timing - {"job"}:
        assert row[key] == old[key], (slot, key)
    evidence = finish()
    for key, value in reference["native"]["evidence"].items():
        assert evidence[key] == value, (slot, key)
    n, t = profile.count, profile.elapsed
    assert n["stroke_physics"] == 0 and n["stroke_monitor"] == 0
    for key, value in zip(
        ("stroke_physics", "scan_poses", "scan_collisions"), native, strict=True
    ):
        n[key] = value.calls
        t[key] = value.nanoseconds * 1e-9
    assert n["stroke_physics"] == row["steps"]
    assert n["replay_physics"] == row["replay_steps"]
    assert (
        sum(c for k, c in n.items() if k.endswith("_physics"))
        == row["steps"] + row["replay_steps"]
    )
    assert n["scan_scan"] == evidence["n_scans"] and n["scan_poses"] > 0
    assert n["scan_collisions"] <= n["scan_poses"]
    assert t["scan_poses"] + t["scan_collisions"] <= t["scan_phase"] <= t["scan_scan"]
    assert t["stroke_physics"] <= row["stroke_s"]
    assert t["replay_physics"] <= row["replay_s"]
    assert n["bank_total"] == n["rank_total"] > 0
    assert t["bank_total"] + t["rank_total"] <= row["proposal_s"]
    assert t["bank_trajectory"] + t["bank_plan"] + t["scan_scan"] <= t["bank_total"]
    assert (
        t["entry"] + t["after"] + row["stroke_s"] + row["proposal_s"]
        <= row["search_s"] + 0.001
    )
    data = {
        "record": row,
        "counts": n,
        "seconds": t,
        "control": {k: old[k] for k in timing},
        "evidence": evidence,
    }
    if variant:
        if accelerated:
            assert n["other_distance"] > 0
            assert n["rank_native_rank"] == n["rank_total"]
        assert len(banks) == n["rank_total"]
        assert all(len(actions) == len(ids) == 192 for _, actions, ids in banks)
        data["banks"] = trial.digest(
            [
                [
                    mode,
                    [[a.cylinder, a.start_xy, a.end_xy, a.fallback] for a in actions],
                    ids,
                ]
                for mode, actions, ids in banks
            ]
        )
        data["cpu"] = sorted(os.sched_getaffinity(0))
        data["node"] = os.uname().nodename
        out = out / variant
    target = out / "records" / f"{slot}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(target)
    print(
        slot,
        "verified",
        row["search_s"],
        row["stroke_s"],
        t["stroke_physics"],
        n["stroke_physics"],
    )


if __name__ == "__main__":
    measure(int(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
