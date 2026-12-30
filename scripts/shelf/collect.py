"""Compact independent worker records and record missing cells explicitly."""

import csv
import gzip
import json
import os
import sys
from pathlib import Path
from shelf_search.evaluation.records import record
from shelf_search.benchmark import design


def collect(root, shard, keys, configs):
    folder = root / "records" / str(shard)
    dest = root / "compact"
    dest.mkdir(exist_ok=True)
    target = dest / f"{shard}.csv.gz"
    missing = []
    writer = None
    with gzip.open(target.with_suffix(".tmp"), "wt") as stream:
        for k in keys:
            path = folder / (k + ".json.gz")
            if not path.exists():
                missing.append(k)
                continue
            with gzip.open(path) as f:
                row = record(json.load(f))
            cfg = configs[row["index"]]
            actual = "{robot}-{slot}-{index}-{budget}".format(**row)
            if (
                k != actual
                or cfg["generator_or_method"] != row["method"]
                or int(cfg["horizon"]) != row["max_depth"]
                or cfg["search"]
                != ("beam3" if row["traversal"] == "beam" else row["traversal"])
                or (cfg["block"] == "controlled") != row["controlled"]
            ):
                raise ValueError(f"design mismatch at {k}")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    target.with_suffix(".tmp").replace(target)
    (dest / f"{shard}.missing").write_text(" ".join(missing))
    print(shard, len(keys) - len(missing), len(missing), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    configs = design()
    lines = (root / "items").read_text().splitlines()
    for i in range(
        int(os.getenv("SLURM_ARRAY_TASK_ID", 0)),
        len(lines),
        int(os.getenv("SLURM_ARRAY_TASK_COUNT", 1)),
    ):
        collect(root, i, lines[i].split(), configs)
