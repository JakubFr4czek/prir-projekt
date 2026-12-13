"""Run on PC-Jakub: py padded-repeat.py PRIOR_BUILD_ROOT FRAMES EMPTY_SCRATCH"""
import csv
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time


class CounterValue(ct.Structure):
    _fields_ = [("status", wt.DWORD), ("value", ct.c_double)]


class LoadGate:
    def __init__(self):
        self.pdh = ct.WinDLL("pdh")
        self.query = wt.HANDLE()
        assert self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)) == 0
        self.counters = []
        for name in (r"\Processor(_Total)\% Processor Time", r"\PhysicalDisk(_Total)\Disk Bytes/sec"):
            handle = wt.HANDLE()
            assert self.pdh.PdhAddEnglishCounterW(self.query, name, 0, ct.byref(handle)) == 0
            self.counters.append(handle)

    def wait(self):
        assert self.pdh.PdhCollectQueryData(self.query) == 0
        for tries in range(1, 301):
            time.sleep(1)
            assert self.pdh.PdhCollectQueryData(self.query) == 0
            readings = []
            for handle in self.counters:
                value = CounterValue()
                rc = self.pdh.PdhGetFormattedCounterValue(handle, 0x200, None, ct.byref(value))
                assert rc == 0 and value.status in (0, 1), (rc, value.status)
                readings.append(value.value)
            cpu, disk = readings
            if cpu <= 15 and disk <= 16 * 1024**2:
                return tries, round(cpu, 3), round(disk / 1024**2, 3)
        raise RuntimeError("PC-Jakub stayed above the pre-launch load limits for five minutes")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measurement(build):
    exe = scratch / "padded.exe"
    shutil.copyfile(prior / f"b-{build}" / "padded.exe", exe)
    assert sha(exe) == binaries[build]
    assert not out.exists()
    attempts, cpu, disk = gate.wait()
    utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    start = time.perf_counter()
    run = subprocess.run([exe, frames, out], cwd=scratch, capture_output=True, check=True, timeout=60)
    wall = (time.perf_counter() - start) * 1000
    rows = list(csv.reader(run.stdout.decode("ascii").splitlines()))
    assert len(rows) == 120 and not run.stderr
    for i, row in enumerate(rows):
        assert (int(row[0]), int(row[1])) == (i, int(i < 20))
    active = [(float(r[2]), float(r[3])) for r in rows[20:]]
    assert all(b >= a for a, b in active) and all(a >= b for (_, b), (a, _) in zip(active, active[1:]))
    p95 = sorted(b - a for a, b in active)[94]
    fps = 100_000 / (active[-1][1] - active[0][0])
    assert {p.name for p in out.iterdir()} == set(expected)
    for name, digest in expected.items():
        path = out / name
        assert sha(path) == digest, name
        path.unlink()
    out.rmdir()
    return dict(build=build, utc=utc, pre_cpu_pct=cpu, pre_disk_MiB_s=disk,
                gate_samples=attempts, wall_ms=round(wall, 6), p95_ms=round(p95, 9),
                fps=round(fps, 6), files_verified=len(expected))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    prior, frames, scratch = (Path(arg).resolve() for arg in sys.argv[1:])
    scratch.mkdir(exist_ok=True)
    assert not any(scratch.iterdir())
    out = scratch / "out"
    selected = Path(__file__).resolve().parent
    with (selected / "binaries.csv").open(newline="") as f:
        binaries = {r["build"]: r["sha256"] for r in csv.DictReader(f) if r["executable"] == "padded.exe"}
    with (selected.parent / "frame-sha256.csv").open(newline="") as f:
        expected = {f"frame_{int(r['frame']):06}.pgm": r["input_sha256"] for r in csv.DictReader(f)}
    assert len(expected) == 120
    assert {p.name: sha(p) for p in frames.glob("*.pgm")} == expected
    gate = LoadGate()
    rng = random.Random(20261124)
    with (scratch / "padded-pairs.csv").open("x", newline="") as f:
        writer = None
        for block in range(1, 7):
            schedule = [("AB", "LR"), ("AB", "RL")] * 2 + [("AA", "LR"), ("AA", "RL")]
            rng.shuffle(schedule)
            for position, (kind, order) in enumerate(schedule, 1):
                row = dict(block=block, pair_in_block=position, comparison=kind, order=order)
                for side in order:
                    result = measurement("selected" if kind == "AB" and side == "R" else "base")
                    row.update({f"{side}_{k}": v for k, v in result.items()})
                for metric in ("p95_ms", "fps"):
                    row[f"delta_{metric}_pct"] = round(100 * (row[f"R_{metric}"] / row[f"L_{metric}"] - 1), 6)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row)[:4] + sorted(list(row)[4:]), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(block, position, kind, order, flush=True)
