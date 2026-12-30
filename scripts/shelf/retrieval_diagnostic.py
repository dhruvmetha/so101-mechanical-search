"""Bounded SO-101 comparison. Run freeze before join. Live runs never use labels."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from shelf_search import make_env, run
from shelf_search.envs.fixtures import layout
from shelf_search.robots.so101.runtime import clearance, fixture, selection

SOURCE = Path("outputs/fresh-33")
CONTROLS = (1604, 22, 878)
OVERLAP = (2126, 2276, 2948)
RANKINGS = ("first", "max_clearance")


def archive(slot):
    with gzip.open(SOURCE / f"results/{slot}.json.gz") as f:
        return json.load(f)


def bank(slot, seed, count):
    scene = json.loads((SOURCE / f"layouts/{slot}.json").read_text())
    data = archive(slot)
    for source in (scene, data):
        assert source["slot"] == slot and source["seed"] == seed
        assert source["positions"] == scene["positions"]
    if slot in CONTROLS + OVERLAP:
        packaged = layout("so101", slot)
        assert packaged["seed"] == seed and packaged["positions"] == scene["positions"]
    items = [
        (row["name"], tuple(np.asarray(a, dtype=np.float32) for a in row["commands"]))
        for row in data["direct"]
        if "commands" in row
    ]
    assert len(items) == count == len(dict(items))
    return scene, items


def freeze(folder):
    with (SOURCE / "analysis/scenes.csv").open() as f:
        panel = [
            (int(r["slot"]), r["seed"], int(r["direct_plans"]))
            for r in csv.DictReader(f)
            if int(r["direct_plans"]) or int(r["slot"]) in CONTROLS
        ]
    assert len(panel) == 48 + len(CONTROLS)
    env, zone = fixture.setup_sweep()
    frozen = []
    try:
        for slot, seed, count in panel:
            scene, items = bank(slot, seed, count)
            start = perf_counter()
            error = fixture.place_checked(env, zone, scene)
            root = fixture.root_state(env)
            setup_s = perf_counter() - start
            rows = []
            for name, commands in items:
                t = perf_counter()
                detail = clearance.validate(env, commands)
                rows.append(dict(name=name, **detail, seconds=perf_counter() - t))
                fixture.check_root(env, root)
            choices = {
                k: (selection.choose(rows, k) or {}).get("name") for k in RANKINGS
            }
            frozen.append(
                dict(
                    slot=slot,
                    seed=seed,
                    error_m=error,
                    setup_s=setup_s,
                    rows=rows,
                    **choices,
                )
            )
    finally:
        env.close()
    with (folder / "choices.json").open("x") as f:
        json.dump(frozen, f, indent=2, allow_nan=False)


def join(folder):
    frozen = json.loads((folder / "choices.json").read_text())
    with gzip.open(SOURCE / "analysis/scores.csv.gz", "rt") as f:
        swept = {
            int(r["slot"]): r
            for r in csv.DictReader(f)
            if r["method"] == "extended" and r["cap"] == "32"
        }
    results = []
    for entry in frozen:
        slot, rows = entry["slot"], entry["rows"]
        data = archive(slot)
        assert data["seed"] == entry["seed"]
        labels = {r["name"]: r["validation"] for r in data["direct"] if "commands" in r}
        assert list(labels) == [r["name"] for r in rows]
        summary = {
            "slot": slot,
            "seed": entry["seed"],
            "plans": len(rows),
            "any_clean": int(any(r["clean"] for r in labels.values())),
            "extended": int(swept[slot]["phase"] == "success"),
            "extended_calls": swept[slot]["calls"],
        }
        for k, name in [
            ("legacy", next(iter(labels), None)),
            *((k, entry[k]) for k in RANKINGS),
        ]:
            r = labels.get(name, {})
            summary[k] = name
            summary[k + "_clean"] = int(r.get("clean", False))
            summary[k + "_stage"] = r.get("stage", "no_plan")
            summary[k + "_reason"] = r.get("reason")
            if k in RANKINGS:
                end = (
                    list(labels).index(name) + 1 if name and k == "first" else len(rows)
                )
                summary[k + "_s"] = sum(r["seconds"] for r in rows[:end])
                summary[k + "_m"] = next(
                    (r.get("clearance_m") for r in rows if r["name"] == name), None
                )
        results.append(summary)
    with (folder / "matched.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def verify_live(folder):
    """Check frozen decisions and command arrays independently of replay results."""
    frozen = json.loads((folder / "choices.json").read_text())
    for entry in frozen:
        slot = entry["slot"]
        if slot not in OVERLAP + CONTROLS:
            continue
        _, items = bank(slot, entry["seed"], len(entry["rows"]))
        for ranking in RANKINGS:
            base = folder / f"live-{slot}-{ranking}"
            trial = json.loads(base.with_suffix(".json").read_text())
            root = trial["root_retrieval"]
            name = entry[ranking]
            assert trial["layout_seed"] == entry["seed"] and root.get("choice") == name
            if ranking == "max_clearance":
                assert [
                    r["name"] for r in root["attempts"] if r["status"] == "feasible"
                ] == list(dict(items))
            if name:
                assert trial["direct"] and trial["replays"] == 1 and trial["calls"] == 0
                with np.load(base.with_suffix(".npz"), allow_pickle=False) as f:
                    assert set(f.files) == {"pick", "pull"}
                    for key, rows in zip(
                        ("pick", "pull"), dict(items)[name], strict=True
                    ):
                        np.testing.assert_array_equal(rows, f[key])
            else:
                assert not trial["direct"] and trial["nodes"][0]["metrics"] is not None
            print(slot, ranking, name)


def regenerate(folder):
    """Check current root geometry against the frozen bank, without replay."""
    frozen = json.loads((folder / "choices.json").read_text())
    results = []
    for x in frozen:
        slot = x["slot"]
        if slot not in OVERLAP + CONTROLS:
            continue
        p = make_env(robot="so101", slot=slot, retrieval="max_clearance")
        try:
            assert x["seed"] == p.backend.scene["seed"]
            root = fixture.root_state(p.backend.env)
            commands, detail = p.backend.direct()
            fixture.check_root(p.backend.env, root)
            rows = detail["attempts"]
            feasible = [r for r in rows if r["status"] == "feasible"]
            assert [r["name"] for r in feasible] == [r["name"] for r in x["rows"]]
            for a, b in zip(feasible, x["rows"], strict=True):
                assert abs(a["clearance_m"] - b["clearance_m"]) < 1e-9
            for ranking in RANKINGS:
                assert (selection.choose(rows, ranking) or {}).get("name") == x[ranking]
            if commands:
                with np.load(
                    folder / f"live-{slot}-max_clearance.npz", allow_pickle=False
                ) as f:
                    for k, v in zip(("pick", "pull"), commands, strict=True):
                        np.testing.assert_array_equal(f[k], v)
            results.append(dict(slot=slot, seed=x["seed"], **detail))
            print(slot, len(feasible), detail["seconds"], flush=True)
        finally:
            p.close()
    with (folder / "regenerated.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


def live(folder):
    """Two independent trials per packaged direct layout and blocked control."""
    for slot in OVERLAP + CONTROLS:
        scene = json.loads((SOURCE / f"layouts/{slot}.json").read_text())
        for ranking in RANKINGS:
            p = make_env(robot="so101", slot=slot, retrieval=ranking)
            try:
                assert scene["seed"] == p.backend.scene["seed"]
                assert scene["positions"] == p.backend.scene["positions"]
                name = f"live-{slot}-{ranking}"
                r = run(p, "phis_native", budget=1, archive=folder / (name + ".npz"))
                r.update(layout_seed=scene["seed"])
                with (folder / (name + ".json")).open("x") as f:
                    json.dump(
                        r, f, indent=2, allow_nan=False, default=lambda x: x.tolist()
                    )
                print(name, r["calls"], r["direct"], r["ok"], r["seconds"], flush=True)
            finally:
                p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("freeze", "join", "live", "verify", "regenerate")
    )
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    {
        "freeze": freeze,
        "join": join,
        "live": live,
        "verify": verify_live,
        "regenerate": regenerate,
    }[args.phase](args.folder)
