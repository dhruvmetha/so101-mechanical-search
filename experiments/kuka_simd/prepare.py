"""Freeze the exact source overlay and original per-scene witnesses."""

import csv
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(exist_ok=False, parents=True)
prior = Path("outputs/kuka-50")
expected = {str(i): {} for i in range(1000, 1320)}
with gzip.open(prior / "results/cells.csv.gz", "rt") as src:
    for r in csv.DictReader(src):
        if r["index"] in ("394", "414"):
            expected[r["slot"]][r["index"]] = {
                k: r[k]
                for k in (
                    "budget",
                    "seed",
                    "calls",
                    "depth",
                    "plans",
                    "verified",
                    "archive",
                    "blockers",
                    "replay_flags",
                    "steps",
                    "replay_steps",
                    "attempts",
                )
            }
assert all(len(s) == 2 for s in expected.values())
(out / "expected.json").write_text(json.dumps(expected, sort_keys=True))
for file in ("trial.py", "compare.py", "job.sh"):
    shutil.copy2(Path(__file__).parent / file, out)
subprocess.run(
    [
        "tar",
        "czf",
        str(out / "overlay.tar.gz"),
        "--exclude=*.so",
        "--exclude=__pycache__",
        "shelf_search/robots/kuka",
    ],
    check=True,
)
with (out / "manifest").open("w") as f:
    subprocess.run(
        [
            "sha256sum",
            "trial.py",
            "compare.py",
            "expected.json",
            "overlay.tar.gz",
            "job.sh",
        ],
        cwd=out,
        stdout=f,
        check=True,
    )
    for line in Path("outputs/kuka-51/cluster").read_text().splitlines()[1:]:
        f.write(line.replace("  ", "  ../") + "\n")
