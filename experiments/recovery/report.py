"""Count one successful archive per layout across independent restarts."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def check(folder, known):
    tasks = json.loads((folder / "tasks.json").read_text())
    indices = set(range(len(tasks)))
    assert {int(p.stem) for p in folder.glob("[0-9]*.json")} == indices
    for index, task in enumerate(tasks):
        row = json.loads((folder / f"{index}.json").read_text())
        assert row["task"] == task and row["slot"] == task["slot"]
        assert known[row["slot"]]["blockers"] == task["blockers"]
        assert 0 <= row["calls"] <= task["search"]["budget"]
        assert row["replays"] == int(row["first"] is not None)
        assert 0 <= row["depth"] <= task["search"]["depth"] == 3
        if not row["replays"]:
            assert row["depth"] == 0 and "audit" not in row
        else:
            assert row["first"]["ok"] == ("audit" in row)
        archive = folder / f"{index}.npz"
        assert archive.exists() == ("audit" in row)
        if archive.exists():
            assert row["depth"] or task["retrieval"] is not None
            assert row["audit"]["ok"] and not row["audit"]["flags"]
            assert row["first"]["ok"] and not row["first"]["flags"]
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == row["sha"]
            if folder.name == "prior":
                assert row["sha"] == known[row["slot"]]["previous"]
            else:
                assert row["audit"]["steps"] == row["first"]["steps"]
            row["path"] = str(archive.relative_to(folder.parent))
        yield row


def report(root, groups):
    known = {s["slot"]: s for s in json.loads((root / "cohort.json").read_text())}
    assert len(known) == 104
    runs = defaultdict(list)
    lines = [
        "# SO-101 solvability audit",
        "",
        (
            "Each counted solution passed a fresh MuJoCo replay from the corrected initial scene. "
            "The shortest sequence found is an upper bound on the required number of sweeps. "
            "The union across trials measures demonstrated solvability. A single planner can achieve a different success rate."
        ),
        "",
        "|Search|Trials|Sweep calls|Plans|Successful trials|Distinct solved|New scenes|Total solved|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    solved = set()
    for group in groups:
        rows = list(check(root / group, known))
        if group == "prior":
            assert {r["slot"] for r in rows} == {
                i for i, s in known.items() if s["previous"]
            }
            assert len(rows) == 13 and all("audit" in r for r in rows)
        elif group in ("broad", "grasps"):
            assert Counter(r["slot"] for r in rows) == {
                slot: 24 if group == "broad" else 2 for slot in known
            }
        elif group == "extra":
            assert Counter(r["slot"] for r in rows) == {
                slot: 64 for slot in known.keys() - solved
            }
        else:
            raise ValueError(f"Unknown phase {group!r}")
        found = {r["slot"] for r in rows if "audit" in r}
        added = found - solved
        solved.update(found)
        lines.append(
            f"|{group}|{len(rows)}|{sum(r['calls'] for r in rows)}|"
            f"{sum(r['replays'] for r in rows)}|{sum('audit' in r for r in rows)}|"
            f"{len(found)}|{len(added)}|{len(solved)}|"
        )
        for r in rows:
            runs[r["slot"]].append(r)
    table = []
    for slot, scene in known.items():
        rows = runs[slot]
        success = [r for r in rows if "audit" in r]
        best = min(success, key=lambda r: (r["depth"], r["calls"])) if success else {}
        table.append(
            {
                "slot": slot,
                "blockers": scene["blockers"],
                "original": scene["original"],
                "trials": len(rows),
                "calls": sum(x["calls"] for x in rows),
                "plans": sum(x["replays"] for x in rows),
                "successes": len(success),
                "shortest": best.get("depth"),
                "archive": best.get("path"),
                "sha256": best.get("sha"),
            }
        )
    with (root / "scenes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines += [
        "",
        "|Group|Failed originally|Solved|Unresolved|0 sweeps|1 sweep|2 sweeps|3 sweeps|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ["All", "no plan", "replay failure", 1, 2, 3, 4]:
        group = [r for r in table if label in ("All", r["original"], r["blockers"])]
        hist = Counter(r["shortest"] for r in group)
        name = (
            f"{label} blocker"
            if label == 1
            else (f"{label} blockers" if isinstance(label, int) else label)
        )
        lines.append(
            f"|{name}|{len(group)}|{len(group) - hist[None]}|{hist[None]}|"
            + "|".join(str(hist[i]) for i in range(4))
            + "|"
        )
    lines += [
        "",
        f"At least {216 + len(solved)}/320 layouts have a verified solution, including the 216 original successes.",
        "",
        "Unresolved slots "
        + (", ".join(str(s) for s in sorted(known.keys() - solved)) or "none"),
        "",
        "[Scene ledger and archive paths](scenes.csv)",
        "",
    ]
    if "broad" in groups:
        lines += [
            "## Coverage of the 24 fresh searches",
            "",
            (
                "The rows accumulate independent searches in the frozen task order. "
                "Methods and traversal change across this sequence. Calls include all trials even after success."
            ),
            "",
            "|Restarts per layout|Verified layouts|Sweep calls|",
            "|---:|---:|---:|",
        ]
        broad = {
            s: [r for r in rows if 62000 <= r["task"]["seed"] < 62024]
            for s, rows in runs.items()
        }
        for n in (1, 2, 4, 8, 12, 16, 20, 24):
            completed = sum(
                any("audit" in r for r in rows[:n]) for rows in broad.values()
            )
            calls = sum(r["calls"] for rows in broad.values() for r in rows[:n])
            lines.append(f"|{n}|{completed}|{calls}|")
        lines.append("")
    if solved != known.keys():
        lines += [
            "## Unresolved layouts",
            "",
            "|Slot|Original failure|Trials|Sweep calls|Plans|Replay flags|",
            "|---:|---|---:|---:|---:|---|",
        ]
        for s in sorted(known.keys() - solved):
            rows = runs[s]
            flags = Counter(", ".join(r["first"]["flags"]) for r in rows if r["first"])
            text = ", ".join(f"{name} ({n})" for name, n in flags.most_common())
            lines.append(
                f"|{s}|{known[s]['original']}|{len(rows)}|{sum(r['calls'] for r in rows)}|{sum(flags.values())}|{text}|"
            )
        lines.append("")
    (root / "RESULT.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    report(Path(sys.argv[1]), sys.argv[2:])
