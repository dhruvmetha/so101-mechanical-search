"""Frozen command format and physical replay checks for single-sweep studies."""

import base64
import io
import zlib
from contextlib import contextmanager
from enum import Enum
from typing import NamedTuple
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np


class StrokeControl(str, Enum):
    HOLD = "hold"
    LINEAR = "linear"


class SweepCommands(NamedTuple):
    plan: object
    first: int
    last: int
    pick: np.ndarray
    pull: np.ndarray
    # Historical five-element command tuples always used zero-order hold.
    stroke_control: StrokeControl = StrokeControl.HOLD
    backoff: bool = False
    settle_frames: int = 0
    release_frames: int = 0


def trajectory(value, label):
    rows = np.asarray(value)
    if (
        rows.ndim != 2
        or rows.shape[1] != 6
        or not len(rows)
        or rows.dtype.kind not in "fiu"
        or not np.isfinite(rows).all()
    ):
        raise ValueError(f"Expected finite, nonempty {label} commands with six columns")
    return rows


@contextmanager
def frozen_retrieval(pick, pull):
    """Use the environment's normal bridge, safety checks and controller."""
    from shelf_search.robots.so101.runtime.so101sim import side_primitives as sp

    with (
        patch.object(sp, "pick", return_value=trajectory(pick, "pick")),
        patch.object(sp, "pull", return_value=trajectory(pull, "pull")),
    ):
        yield


def pack(commands):
    plan, first, last, pick, pull, control, backoff, wait, reverse = SweepCommands(
        *commands
    )
    stream = io.BytesIO()
    fields = {
        "push": plan.trajectory,
        "first": first,
        "last": last,
        "pick": pick,
        "pull": pull,
    }
    control = StrokeControl(control)
    if control != StrokeControl.HOLD:
        fields["stroke_control"] = control.value
    if backoff:
        fields["backoff"] = True
    if reverse:
        fields["release_frames"] = reverse
    if wait:
        fields["settle_frames"] = wait
    np.savez(stream, **fields)
    return base64.b64encode(zlib.compress(stream.getvalue(), 3)).decode("ascii")


def check_replay(record, proposal):
    """Check the selected trajectory, independent of which arm owns its validation."""
    result = record["result"]
    for key in ("start", "end"):
        if list(result[key]) != list(proposal[key]):
            raise ValueError(f"Replay {key} mismatch")
    if result["prefix"] != proposal["entry_plan"]["prefix"]:
        raise ValueError("Replay entry prefix mismatch")
    try:
        payload = zlib.decompress(base64.b64decode(record["commands"], validate=True))
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            saved = StrokeControl(
                archive["stroke_control"].item()
                if "stroke_control" in archive
                else "hold"
            )
            if any(
                saved != row.get("stroke_control", "hold") for row in (proposal, result)
            ):
                raise ValueError("Search and replay stroke controllers differ")
            backoff = archive["backoff"].item() if "backoff" in archive else False
            if type(backoff) is not bool or any(
                backoff != row.get("backoff", False) for row in (proposal, result)
            ):
                raise ValueError("Search and replay backoff differ")
            for key in ("push", "pick", "pull"):
                trajectory(archive[key], key)
            first, last = (archive[k].item() for k in ("first", "last"))
            if (
                type(first) is not int
                or type(last) is not int
                or not 0 < first < last
                or last - first != proposal["frames"]
                or last - first >= len(archive["push"])
            ):
                raise ValueError("Invalid frozen stroke boundaries")
            wait = archive["settle_frames"].item() if "settle_frames" in archive else 0
            if (
                type(wait) is not int
                or not 0 <= wait < last - first
                or any(
                    wait != row.get("settle_frames", 0) for row in (proposal, result)
                )
            ):
                raise ValueError("Inconsistent settle duration")
            reverse = (
                archive["release_frames"].item() if "release_frames" in archive else 0
            )
            if (
                type(reverse) is not int
                or reverse < 0
                or any(
                    reverse != row.get("release_frames", 0)
                    for row in (proposal, result)
                )
                or (reverse and (not wait or backoff or reverse + wait >= last - first))
            ):
                raise ValueError("Inconsistent release duration")
            if wait and (
                backoff
                or not proposal.get("settled")
                or (result["isolated"] and not result.get("settled"))
            ):
                raise ValueError("Invalid settle result")
    except (BadZipFile, zlib.error, KeyError, EOFError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid replay commands ({exc})") from exc
    if result["isolated"]:
        required = (
            "clean",
            "strict",
            "held_pick",
            "held_end",
            "simulator_success",
            "full",
            "stroke_hit",
        )
        forbidden = (
            "pick_arm_gray",
            "pick_red_gray",
            "pull_arm_gray",
            "pull_red_gray",
            "entry_hit",
            "sweep_arm_red",
            "exit_hit",
            "toppled",
            "reason",
        )
        if (
            result.get("backoff_violation", False)
            or not all(result[k] for k in required)
            or any(result[k] for k in forbidden)
            or not 0 < result["gap_mm"] < np.inf
            or result["cost"] != 2
        ):
            raise ValueError("Inconsistent clean replay")
