"""Validate paired replays, including on no-plan scenes. Record every discrepancy."""

import csv
import json
import sys
from math import isfinite
from pathlib import Path


def compare(slot, folder):
    expected = json.loads(Path("expected.json").read_text())[str(slot)]
    data = []
    for idx in (414, 394):
        triple = [
            json.loads((folder / f"{slot}-{idx}-{mode}.json").read_text())
            for mode in ("ref", "fast", "audit")
        ]
        ref, fast, audit = triple
        assert [r["mode"] for r in triple] == ["ref", "fast", "audit"]
        skip = {
            "mode",
            "native",
            "job",
            "search_s",
            "replay_s",
            "stroke_s",
            "proposal_s",
        }
        for row in triple:
            assert row["slot"] == slot and row["index"] == idx
            assert (
                row["blockers"] == slot % 4 + 1
                and row["budget"] == 32
                and row["max_depth"] == 3
            )
            assert all(
                isfinite(row[k]) and row[k] >= 0
                for k in ("search_s", "replay_s", "stroke_s", "proposal_s")
            )
        diffs = [
            key
            for key in sorted(ref.keys() - skip)
            if not ref[key] == fast[key] == audit[key]
        ]
        if fast["native"] != audit["native"]:
            diffs.append("native")
        historic = expected[str(idx)]
        history = [k for k, v in historic.items() if str(ref[k]) != v]
        data.append(
            dict(
                slot=slot,
                index=idx,
                method=ref["method"],
                blockers=ref["blockers"],
                differences=",".join(diffs),
                history=",".join(history),
                verified=ref["verified"],
                calls=ref["calls"],
                plans=ref["plans"],
                depth=ref["depth"],
                fast_verified=fast["verified"],
                fast_calls=fast["calls"],
                **{
                    m + "_" + k: r[k]
                    for m, r in [("ref", ref), ("fast", fast), ("audit", audit)]
                    for k in ("search_s", "proposal_s", "stroke_s", "replay_s")
                },
                **fast["native"],
            )
        )
    return data


def report(root):
    rows = [
        entry
        for slot in range(1000, 1320)
        for entry in compare(slot, root / "records" / str(slot))
    ]
    assert len(rows) == 640

    def save(name, table):
        with (root / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)

    save("paired.csv", rows)
    summary = []
    lines = [
        "# KUKA collision acceleration on the wide shelf",
        "",
        "Three runs per method and scene pair the frozen reference with the optimized planner and a separate audit. The audit checks SIMD clearances with MuJoCo. Search excludes the subsequent independent replay. Times are seconds per scene, including failures.",
        "",
        "| Method | Blockers | Scenes | Reference wins | Optimized wins | Calls before / after | Search before / after | Speedup | Differences |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in (414, 394):
        for b in (0, 1, 2, 3, 4):
            g = [r for r in rows if r["index"] == i and (not b or r["blockers"] == b)]
            assert len(g) == (80 if b else 320)

            def total(k, g=g):
                return sum(x[k] for x in g)

            def mean(k, g=g):
                return total(k) / len(g)

            d = dict(
                method=g[0]["method"],
                blockers=b or "all",
                n=len(g),
                ref=total("verified"),
                fast=total("fast_verified"),
                calls=mean("calls"),
                fast_calls=mean("fast_calls"),
                diff=sum(bool(x["differences"]) for x in g),
                history=sum(bool(x["history"]) for x in g),
                speedup=mean("ref_search_s") / mean("fast_search_s"),
                certified=total("certified"),
                exact=total("exact"),
                **{k: total(k) for k in g[0] if k.endswith("_hits")},
                **{k: mean(k) for k in g[0] if k.endswith("_s")},
            )
            summary.append(d)
            lines.append(
                "| {method} | {blockers} | {n} | {ref} | {fast} | {calls:.2f} / {fast_calls:.2f} | {ref_search_s:.2f} / {fast_search_s:.2f} | {speedup:.2f}× | {diff} |".format(
                    **d
                )
            )
    save("summary.csv", summary)
    failures = sum(bool(r["differences"] or r["history"]) for r in rows)
    lines += [
        "",
        f"Pairs with current or historical disagreements: {failures} of 640. Dense samples certified by SIMD: {sum(r['certified'] for r in rows):,}. Exact dense samples: {sum(r['exact'] for r in rows):,}.",
        "",
        "Certification counts cover packed dense paths only. Fallback checks cover ambiguous geometry and path boundaries. See paired.csv for decision or archive differences.",
    ]
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")
    if failures or any(d["certified"] == 0 for d in summary):
        raise SystemExit(2)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report(Path.cwd())
    else:
        rows = compare(int(sys.argv[1]), Path(sys.argv[2]))
        print(json.dumps(rows))
        if any(r["differences"] or r["history"] for r in rows) or not sum(
            r["certified"] for r in rows
        ):
            raise SystemExit(2)
