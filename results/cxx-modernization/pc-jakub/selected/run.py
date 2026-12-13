"""Run from an isolated scratch root with the layout documented in README.md."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

report = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(report / "harness"))
import bench

root = Path.cwd()
previous = root.parent / "2026-11-24-act-as-the-test-sub-db0c13b1"
os.environ["PATH"] = str(previous / "opencv/build/x64/vc16/bin") + os.pathsep + os.environ["PATH"]
product = ("sync", "slot1", "slot2", "generic2", "cpu")


def verify_inputs():
    groups = [(bench.frames, "input_sha256"), (bench.refs, "r3_sha256"), (root / "radius2", "r2_sha256")]
    with (report / "frame-sha256.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    with (report / "fixtures.csv").open(newline="") as f:
        fixtures = list(csv.DictReader(f))
    assert len(manifest) == 120
    for (directory, column), fixture in zip(groups, fixtures[1:4], strict=True):
        combined = hashlib.sha256()
        for path, row in zip(sorted(directory.glob("*.pgm")), manifest, strict=True):
            data = path.read_bytes()
            assert hashlib.sha256(data).hexdigest() == row[column], path
            combined.update(data)
        assert combined.hexdigest() == fixture["sha256"], directory
        print(fixture["input"], len(manifest), combined.hexdigest())
    for path, fixture in [(bench.prior / "build-original/pipeline.exe", fixtures[0]),
                          (root / "fixture.avi", fixtures[4])]:
        assert bench.sha(path) == fixture["sha256"], path
        print(fixture["input"], 1, fixture["sha256"])


def timed(cases):
    for case in cases:
        for pair in range(1, 7):
            order = ("base", "selected") if pair % 2 else ("selected", "base")
            for position, build in enumerate(order, start=1):
                bench.run("selected", case, build, pair, position)


def audit():
    # Preserve the digest the original harness computes before it removes each export.
    original_sha = bench.sha
    def record_mask(path):
        digest = original_sha(path)
        if path.parent.name == "masks":
            with (path.parent.parent / "mask-hashes.csv").open("a", newline="") as f:
                csv.writer(f).writerow((path.name, digest))
        return digest
    bench.sha = record_mask
    try:
        for case in product:
            for build in ("base", "selected"):
                bench.run("selected", case, build, 0, 0, audit=True)
    finally:
        bench.sha = original_sha


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "verify":
        verify_inputs()
    elif mode == "live":
        timed(("eof", "quit"))
    elif mode == "measure":
        with (root / "telemetry.csv").open("w", newline="") as f:
            query = "timestamp,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu"
            monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=" + query, "--format=csv,nounits", "-lms", "500"], stdout=f)
            try:
                timed((*product, "pgm", "padded"))
            finally:
                monitor.terminate()
                monitor.wait()
    elif mode == "audit":
        audit()
    else:
        raise SystemExit("expected verify, live, measure, or audit")
