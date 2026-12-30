"""Read the frozen robot-specific scene coordinates without consulting trial outcomes."""

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_FIXTURES = {"so101": "fresh33", "kuka_iiwa14_robotiq3f": "kuka02"}
_PANELS = {(robot, name): robot for robot, name in DEFAULT_FIXTURES.items()}
_PANELS["so101", "fresh33_parked"] = "so101"
_PANELS["kuka_iiwa14_robotiq3f", "kuka_wide"] = "kuka_wide"


def resolve_fixture(robot, fixture):
    name = DEFAULT_FIXTURES.get(robot) if fixture is None else fixture
    if (robot, name) not in _PANELS:
        raise ValueError("unsupported robot/fixture")
    return name


@lru_cache
def _scenes(robot, fixture):
    filename = _PANELS[robot, resolve_fixture(robot, fixture)]
    return json.loads((DATA / f"{filename}.json").read_text())


def panel(robot, split="main", *, fixture=None):
    if split not in ("pilot", "main"):
        raise ValueError("unknown split")
    return [
        int(i) for i, row in _scenes(robot, fixture).items() if row["split"] == split
    ]


def layout(robot, slot, *, fixture=None):
    try:
        return deepcopy(_scenes(robot, fixture)[str(slot)]["layout"])
    except KeyError as exc:
        raise ValueError(f"slot {slot} is outside the packaged panel") from exc
