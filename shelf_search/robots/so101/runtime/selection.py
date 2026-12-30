"""Opt-in SO-101 geometry policy. No access to replay or search feedback."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from . import approach, clearance, grasp


def candidates(env, seed, grid_seed):
    nominal, info = approach.plan(env, seed)
    reason = info.get("reason")
    yield (
        "original",
        nominal,
        ("carry_" if "carry" in info else "") + (reason or info["status"]),
    )
    if reason != "red_outside_action_box":
        for variant, commands, status in grasp.alternatives(
            env, grid_seed, recover_ik=True
        ):
            yield variant.name, commands, status


def qualifies(row, minimum):
    return row["status"] == "feasible" and (
        minimum is None or row["clearance_m"] >= minimum
    )


def choose(rows, ranking, minimum=None):
    """Stable grid order breaks ties. The floor controls eligibility independently."""
    eligible = (r for r in rows if qualifies(r, minimum))
    if ranking == "first":
        return next(eligible, None)
    if ranking == "max_clearance":
        return max(eligible, key=lambda r: r["clearance_m"], default=None)
    raise ValueError("unknown retrieval ranking")


@dataclass(frozen=True)
class Policy:
    ranking: str
    min_clearance_m: float | None = None

    def __post_init__(self):
        if self.ranking not in ("first", "max_clearance"):
            raise ValueError("unknown retrieval ranking")
        m = self.min_clearance_m
        if m is not None and (not isfinite(m) or m < 0):
            raise ValueError("expected nonnegative finite clearance in metres")

    def __call__(self, env, seed, *, grid_seed=None):
        start = perf_counter()
        rows, plans = [], {}
        for name, commands, status in candidates(
            env, seed, seed if grid_seed is None else grid_seed
        ):
            if commands is None:
                rows.append({"name": name, "status": status})
                continue
            row = dict(name=name, **clearance.validate(env, commands))
            rows.append(row)
            if qualifies(row, self.min_clearance_m):
                plans[name] = commands
                if self.ranking == "first":
                    break
        choice = choose(rows, self.ranking, self.min_clearance_m)
        info = {"attempts": rows, "seconds": perf_counter() - start}
        if choice is None:
            fragile = any(r["status"] == "feasible" for r in rows)
            status = "below_clearance" if fragile else "blocked"
            if not fragile and any(r["status"].startswith("carry_") for r in rows):
                status = "carry_blocked"
            return None, dict(info, status=status)
        return plans[choice["name"]], dict(
            info,
            status="feasible",
            choice=choice["name"],
            clearance_m=choice["clearance_m"],
        )
