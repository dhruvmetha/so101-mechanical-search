"""One isolated benchmark cell, with optional frozen plan output."""

import argparse
import gzip
import json
import os
import socket
from pathlib import Path
from time import perf_counter

from . import make_env, run
from .benchmark import configuration
from .envs.shelf import FIXTURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=FIXTURES)
    parser.add_argument("slot", type=int)
    parser.add_argument("index", type=int, help="zero-based row in data/design.csv")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--sweep-planning", choices=("legacy", "lazy"), default="legacy")
    parser.add_argument(
        "--fixture", help="override the robot's default panel, e.g. kuka_wide"
    )
    parser.add_argument("--retrieval", choices=("first", "max_clearance"))
    parser.add_argument("--min-clearance-m", type=float)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--record", type=Path, help="write detailed .json.gz trace")
    args = parser.parse_args()
    settings = configuration(args.index)
    if args.budget is not None:
        settings["budget"] = args.budget
    t = perf_counter()
    problem = make_env(
        robot=args.robot,
        slot=args.slot,
        fixture=args.fixture,
        sweep_planning=args.sweep_planning,
        retrieval=args.retrieval,
        min_clearance_m=args.min_clearance_m,
    )
    try:
        setup = perf_counter() - t
        report = run(problem, archive=args.archive, **settings)
    finally:
        problem.close()
    report.update(
        index=args.index,
        setup_seconds=setup,
        host=socket.gethostname(),
        job=os.getenv("SLURM_JOB_ID"),
        stroke_seconds=sum(a[4].get("stroke_s", 0.0) for a in report["attempts"]),
    )
    if args.record:
        with gzip.open(args.record, "xt", compresslevel=2) as f:
            json.dump(report, f, allow_nan=False, default=lambda v: v.tolist())
    fields = [
        "robot",
        "slot",
        "index",
        "method",
        "calls",
        "depth",
        "ok",
        "search_seconds",
        "stroke_seconds",
        "replay_seconds",
    ]
    if args.sweep_planning == "lazy":
        fields.append("sweep_planning")
    if args.fixture:
        fields.append("fixture")
    if args.retrieval:
        fields.extend(
            ("retrieval", "min_clearance_m", "retrieval_seconds", "direct", "replays")
        )
    print(json.dumps({k: report[k] for k in fields}, default=lambda v: v.tolist()))


if __name__ == "__main__":
    main()
