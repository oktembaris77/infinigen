# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

"""Generate independent room layouts in bounded Blender processes."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Job:
    seed: int
    output: Path
    process: subprocess.Popen
    started: float


def resident_kib(pid: int) -> int:
    """Read the Linux process RSS. A child may exit between polling and reading."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return 0
    return next(
        (int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")),
        0,
    )


def run_batch(args: argparse.Namespace, generator_args: list[str]) -> dict:
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    threads = args.threads or max(1, (cpu_count or 1) // args.workers)
    environment = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[key] = str(threads)

    pending = deque(args.seeds)
    running: list[Job] = []
    completed = {}
    peak = 0
    start = time.monotonic()
    try:
        while pending or running:
            while pending and len(running) < args.workers:
                seed = pending.popleft()
                output = args.output / f"seed_{seed}"
                output.mkdir()
                command = [
                    sys.executable, "-m", "infinigen2.generate", args.generator,
                    "--seed", str(seed), "--layout-json", "--cpu_threads", str(threads),
                    "--output", str(output), *generator_args,
                ]
                with (output / "generate.log").open("wb") as log:
                    process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
                running.append(Job(seed, output, process, time.monotonic()))
            peak = max(peak, sum(resident_kib(job.process.pid) for job in running))
            for job in running[:]:
                code = job.process.poll()
                if code is None:
                    continue
                running.remove(job)
                passed = code == 0 and (job.output / "layout.json").is_file()
                completed[job.seed] = {
                    "exit_code": code,
                    "status": "PASS" if passed else "FAIL",
                    "seconds": round(time.monotonic() - job.started, 3),
                }
                print(f"Seed {job.seed} {completed[job.seed]['status']}", flush=True)
            if running:
                time.sleep(0.1)
    finally:
        for job in running:
            if job.process.poll() is None:
                job.process.terminate()
        for job in running:
            try:
                job.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                job.process.kill()
                job.process.wait()

    return {
        "workers": args.workers,
        "threads_per_worker": threads,
        "seconds": round(time.monotonic() - start, 3),
        "peak_sampled_child_rss_kib": peak if Path("/proc/self/status").is_file() else None,
        "jobs": {seed: completed[seed] for seed in args.seeds},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate layout JSON for several seeds in parallel. Pass generator options after --."
    )
    parser.add_argument("generator")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, help="CPU threads per worker; defaults to available CPUs divided by workers")
    argv = sys.argv[1:]
    boundary = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:boundary])
    generator_args = argv[boundary + 1:]
    if args.workers < 1 or (args.threads is not None and args.threads < 1):
        parser.error("worker and thread counts must be positive")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("seeds must be unique non-negative integers")
    for flag in generator_args:
        if flag.startswith(("--seed", "--out", "--layout-json", "--cpu_threads", "--save_blend", "--trace")) or flag == "-o":
            parser.error(f"{flag} is managed by the batch command")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "batch.json").exists() or any(
        (args.output / f"seed_{seed}").exists() for seed in args.seeds
    ):
        parser.error("output already contains results for this batch")
    summary = run_batch(args, generator_args)
    (args.output / "batch.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return int(any(job["status"] != "PASS" for job in summary["jobs"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
