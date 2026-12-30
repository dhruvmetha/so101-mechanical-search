"""Audit a search ledger before counting it in an evaluation."""

from collections import Counter
from statistics import mean
from math import isfinite

STAGES = ("entry", "sweep", "withdrawal", "grasp_blocked", "carry_blocked", "goal")
TIMES = ("search_s", "replay_s", "stroke_s", "proposal_s")


def record(r):
    attempts = r["attempts"]
    replay = r.get("replay", {})
    direct = r.get("direct", False)
    if (
        not 0 <= r["depth"] <= r["max_depth"]
        or type(direct) is not bool
        or (
            direct
            and (
                r["robot"] != "so101"
                or "retrieval" not in r
                or r["depth"]
                or attempts
                or r.get("timeout")
            )
        )
        or r["replays"] != int(direct or r["depth"] > 0)
        or bool(replay) != bool(r["replays"])
        or r["ok"] != bool(replay.get("ok"))
        or (r["ok"] and (replay["flags"] or not all(replay.get("stroke_hits", [True]))))
    ):
        raise ValueError("invalid terminal validation")
    stages = Counter()
    calls = steps = hits = 0
    for depth, _, charge, stage, detail in attempts:
        n = detail.get("steps", 0)
        if n < 0 or charge != int(n > 0) or not 1 <= depth <= r["max_depth"]:
            raise ValueError("invalid attempt")
        steps += n
        calls += charge
        hits += bool(detail.get("stroke_hit"))
        stages[stage] += 1
    if steps != r["steps"] or calls != r["calls"] or calls > r["budget"]:
        raise ValueError("invalid physical call count")
    row = {
        key: r[key]
        for key in (
            "robot",
            "slot",
            "index",
            "method",
            "traversal",
            "controlled",
            "max_depth",
            "budget",
            "seed",
            "blockers",
            "calls",
            "steps",
            "depth",
        )
    }
    row.update(
        verified=int(r["ok"]),
        plans=r["replays"],
        replay_steps=replay.get("steps", 0),
        replay_flags="|".join(map(str, replay.get("flags", []))),
        attempts=len(attempts),
        timeout=int(bool(r.get("timeout"))),
        hits=hits,
        search_s=r["search_seconds"],
        replay_s=r["replay_seconds"],
        stroke_s=r["stroke_seconds"],
        proposal_s=r["proposal_s"],
        archive=r.get("archive_sha", ""),
    )
    if "retrieval" in r:
        row.update(
            direct=int(direct),
            retrieval=r["retrieval"],
            min_clearance_m=r.get("min_clearance_m"),
            retrieval_s=r["retrieval_seconds"],
        )
    if any(
        not isfinite(row[f]) or row[f] < 0 for f in (*TIMES, "retrieval_s") if f in row
    ):
        raise ValueError("invalid duration")
    row.update({k: stages[k] for k in STAGES})
    row["other_attempts"] = len(attempts) - sum(row[k] for k in STAGES)
    return row


def summarize(rows):
    n = len(rows)
    if (
        not n
        or len(
            {(x["robot"], x["slot"], x["index"], x["seed"], x["budget"]) for x in rows}
        )
        != n
    ):
        raise ValueError("empty or duplicate evaluation cell")
    total = {
        k: sum(int(x[k]) for x in rows)
        for k in (
            "plans",
            "verified",
            "attempts",
            "hits",
            "timeout",
            "other_attempts",
            *STAGES,
        )
    }
    means = {
        "mean_" + k: mean(float(x[k]) for x in rows) for k in ("calls", "steps", *TIMES)
    }
    if any(x.get("retrieval") for x in rows):
        total["direct"] = sum(int(x["direct"]) for x in rows)
        means["mean_retrieval_s"] = mean(float(x["retrieval_s"]) for x in rows)
    return dict(
        trials=n,
        success_pct=100 * total["verified"] / n,
        replay_failures=total["plans"] - total["verified"],
        **means,
        **total,
    )


def grouped(rows, slots, indices):
    """Produce a report only when every configuration covers every scene once."""
    from collections import defaultdict

    by_arm = defaultdict(list)
    for row in rows:
        by_arm[int(row["index"])].append(row)
    if set(by_arm) != set(indices):
        raise ValueError("missing or unexpected design rows")
    result = []
    for index, group in sorted(by_arm.items()):
        if len(group) != len(slots) or {int(r["slot"]) for r in group} != set(slots):
            raise ValueError(
                f"incomplete or duplicated panel for configuration {index}"
            )
        common = {}
        for key in (
            "robot",
            "method",
            "traversal",
            "controlled",
            "max_depth",
            "budget",
            "seed",
        ):
            values = {str(x[key]) for x in group}
            if len(values) != 1:
                raise ValueError(f"inconsistent {key} in configuration {index}")
            common[key] = values.pop()
        if any(x.get("retrieval") for x in group):
            for key in ("retrieval", "min_clearance_m"):
                values = {str(x.get(key)) for x in group}
                if len(values) != 1:
                    raise ValueError("mixed retrieval settings")
                common[key] = values.pop()
        strata = defaultdict(list)
        for row in group:
            strata[str(row["blockers"])].append(row)
        for name, subset in [("all", group), *sorted(strata.items())]:
            result.append(dict(index=index, group=name, **common, **summarize(subset)))
    return result
