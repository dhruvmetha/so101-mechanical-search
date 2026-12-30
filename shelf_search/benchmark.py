"""The fixed 320-scene benchmark and held-out smoke scenes."""

import csv
from .envs.fixtures import DATA, panel as panel
from .proposals.registry import POLICIES


def design():
    with (DATA / "design.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if {r["generator_or_method"] for r in rows} != set(POLICIES) | {"phim", "i_m4m"}:
        raise RuntimeError("benchmark and planner registry disagree")
    return rows


def configuration(index):
    rows = design()
    if not 0 <= index < len(rows):
        raise ValueError("invalid design index")
    row = rows[index]
    method = row["generator_or_method"]
    return dict(
        method=method,
        traversal="beam" if row["search"] == "beam3" else row["search"],
        controlled=row["block"] == "controlled",
        budget=int(row["budget"]),
        depth=int(row["horizon"]),
        timeout=120 if method == "i_m4m" else None,
    )


def full_panel(robot):
    """Yield each main-panel search once, in scene and then design order."""
    rows = design()
    for slot in panel(robot):
        for index, row in enumerate(rows):
            yield robot, slot, index, int(row["budget"])
