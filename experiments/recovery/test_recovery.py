"""Test the cohort and fail closed on corrupt or incomplete replay evidence."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from experiments.recovery.report import check
from experiments.recovery.tasks import extra, panel


def test_design():
    scenes = json.loads(Path(__file__).with_name("cohort.json").read_text())
    assert len(scenes) == len({s["slot"] for s in scenes}) == 104
    assert Counter(s["original"] for s in scenes) == {
        "no plan": 73,
        "replay failure": 31,
    }
    for design, n in ((panel, 24), (extra, 64)):
        rows = list(design(scenes))
        assert len(rows) == len({(r["slot"], r["seed"]) for r in rows}) == 104 * n
        assert all(
            r["search"]["depth"] == 3 and r["search"]["budget"] == 64 for r in rows
        )


def test_requires_an_independent_replay_and_untampered_archive(tmp_path):
    scene = {"slot": 1, "blockers": 1}
    task = next(panel([scene]))
    (tmp_path / "tasks.json").write_text(json.dumps([task]))
    known = {1: scene}

    def read():
        return list(check(tmp_path, known))

    with pytest.raises(AssertionError):
        read()
    archive = tmp_path / "0.npz"
    archive.write_bytes(b"test")
    replay = {"ok": True, "flags": [], "steps": 100}
    record = {
        "task": task,
        "slot": 1,
        "calls": 1,
        "replays": 1,
        "first": replay,
        "depth": 1,
        "sha": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    result = tmp_path / "0.json"
    result.write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        read()
    record["audit"] = replay
    result.write_text(json.dumps(record))
    assert len(read()) == 1
    archive.write_bytes(b"changed")
    with pytest.raises(AssertionError):
        read()
