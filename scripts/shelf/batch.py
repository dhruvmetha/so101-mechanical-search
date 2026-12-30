"""Execute independent benchmark cells in separate processes with an atomic trace per cell."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

out = Path(sys.argv[1])
index = int(os.environ["SLURM_ARRAY_TASK_ID"])
dest = out / "records" / str(index)
dest.mkdir(parents=True, exist_ok=True)
items = (out / "items").read_text().splitlines()[index].split()
width = int(os.environ["SLURM_CPUS_PER_TASK"])
cpus = sorted(os.sched_getaffinity(0))
if not 0 < width <= min(len(cpus), len(items)):
    raise ValueError("invalid CPU allocation or too few cells for task")
log_lock = threading.Lock()


def worker(i):
    errors = 0
    for key in items[i::width]:
        target = dest / (key + ".json.gz")
        if target.exists():
            continue
        robot, slot, arm, budget = key.split("-")
        with tempfile.TemporaryDirectory() as directory:
            started = time.perf_counter()
            cmd = [
                "taskset",
                "-c",
                str(cpus[i]),
                sys.executable,
                "-P",
                "-m",
                "shelf_search",
                robot,
                slot,
                arm,
                "--budget",
                budget,
                "--record",
                "row.gz",
            ]
            try:
                step = subprocess.run(
                    cmd, cwd=directory, capture_output=True, timeout=1800
                )
                log = step.stdout + step.stderr
                code = step.returncode
            except subprocess.TimeoutExpired as exc:
                code = 124
                log = (exc.stdout or b"") + (exc.stderr or b"")
            if code:
                errors += 1
                (dest / (key + ".error")).write_bytes(log + f"\nexit {code}\n".encode())
            else:
                tmp = target.with_suffix(".pending")
                shutil.copyfile(Path(directory) / "row.gz", tmp)
                tmp.replace(target)
                if step.stderr:
                    (dest / (key + ".warnings")).write_bytes(step.stderr)
            with log_lock:
                print(f"{key} {code} {time.perf_counter() - started:.3f}", flush=True)
    return errors


with ThreadPoolExecutor(width) as pool:
    sys.exit(int(sum(pool.map(worker, range(width))) > 0))
