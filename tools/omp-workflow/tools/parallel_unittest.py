#!/usr/bin/env python3
"""Run unittest discovery in parallel subprocess buckets with exact suite parity."""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path


def _discover_subs(start_dir: str) -> list[unittest.TestSuite]:
    cwd = Path.cwd().resolve()
    tests_dir = (cwd / start_dir).resolve()
    for p in (str(cwd), str(tests_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    suite = unittest.TestLoader().discover(start_dir=str(tests_dir))
    return list(suite)


def _make_buckets(subs: list[unittest.TestSuite], bucket_count: int) -> list[list[int]]:
    nonempty = [(s.countTestCases(), idx) for idx, s in enumerate(subs) if s.countTestCases() > 0]
    nonempty.sort(key=lambda x: (-x[0], x[1]))
    n = max(1, min(bucket_count, len(nonempty)))
    buckets: list[list[int]] = [[] for _ in range(n)]
    loads = [0] * n
    for weight, idx in nonempty:
        b = min(range(n), key=loads.__getitem__)
        buckets[b].append(idx)
        loads[b] += weight
    return [b for b in buckets if b]


def _run_indices(start_dir: str, indices: list[int]) -> int:
    subs = _discover_subs(start_dir)
    selected = unittest.TestSuite([subs[i] for i in indices])
    expected = selected.countTestCases()
    buf = io.StringIO()
    res = unittest.TextTestRunner(stream=buf, verbosity=1).run(selected)
    out = buf.getvalue()
    if not res.wasSuccessful() or res.testsRun != expected:
        sys.stderr.write(out)
        if res.testsRun != expected:
            sys.stderr.write(f"\nERROR: ran {res.testsRun} != expected {expected}\n")
        return 1
    print(f"OK {res.testsRun}", flush=True)
    return 0


def _spawn_bucket(script: Path, start_dir: str, indices: list[int], cwd: Path) -> tuple[int, int, str]:
    idx_arg = ",".join(str(i) for i in indices)
    cmd = [
        sys.executable, "-B", str(script),
        "-s", start_dir, "--indices", idx_arg,
    ]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return r.returncode, 0, (r.stdout + "\n" + r.stderr).strip()
    ran = 0
    for ln in r.stdout.splitlines():
        if ln.startswith("OK "):
            ran += int(ln.split()[1])
    return 0, ran, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-s", "--start-dir", default="tests")
    ap.add_argument("-t", "--top-level-dir", default=".")
    ap.add_argument("-j", "--workers", type=int, default=8)
    ap.add_argument("--indices", default="", help="Internal worker mode: comma-separated suite indices")
    args = ap.parse_args()

    if args.indices:
        indices = [int(x) for x in args.indices.split(",") if x]
        return _run_indices(args.start_dir, indices)

    cwd = Path.cwd().resolve()
    t0 = time.monotonic()
    subs = _discover_subs(args.start_dir)
    expected_total = sum(s.countTestCases() for s in subs)
    if expected_total == 0:
        print("未发现任何单测用例", file=sys.stderr)
        return 2

    buckets = _make_buckets(subs, max(1, args.workers) * 3)
    workers = max(1, min(args.workers, len(buckets)))
    script = Path(__file__).resolve()

    total_ran = 0
    failed: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_spawn_bucket, script, args.start_dir, b, cwd) for b in buckets]
        for fut in concurrent.futures.as_completed(futs):
            rc, ran, out = fut.result()
            total_ran += ran
            if rc != 0:
                failed.append(out)

    elapsed = time.monotonic() - t0
    if failed:
        for msg in failed:
            print(msg, file=sys.stderr)
            print("-" * 60, file=sys.stderr)
        print(f"FAILED: {len(failed)}/{len(buckets)} 批失败 ({elapsed:.2f}s)", file=sys.stderr)
        return 1

    if total_ran != expected_total:
        print(f"FAILED: ran {total_ran} != expected {expected_total}", file=sys.stderr)
        return 1

    print(f"Ran {total_ran} tests in {elapsed:.2f}s (parallel x{workers}, {len(buckets)} buckets)\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
