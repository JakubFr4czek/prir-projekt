"""Run the direct PR #3 comparison in a fresh PC-Jakub sibling scratch."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

root = Path.cwd()
archive = root / "report/results/cxx-modernization/pc-jakub"
sys.dont_write_bytecode = True
sys.path.insert(0, str(archive / "harness"))
import bench

cases = ("sync", "slot1", "slot2", "generic2", "cpu")
with (archive / "frame-sha256.csv").open(newline="") as f:
    manifest = list(csv.DictReader(f))
assert len(manifest) == 120

def verify_fixture():
    for directory, field in [(bench.frames, "input_sha256"), (bench.refs, "r3_sha256"),
                             (root / "radius2", "r2_sha256")]:
        for path, expected in zip(sorted(directory.glob("*.pgm")), manifest, strict=True):
            assert bench.sha(path) == expected[field], path

def measure():
    for case in cases:
        for pair in range(1, 7):
            order = ("base", "final") if pair % 2 else ("final", "base")
            for pos, build in enumerate(order, 1):
                bench.run("pr3", case, build, pair, pos)

def audit():
    # Capture each export digest while the original harness compares it with the oracle.
    def record(path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.parent.name == "masks":
            with (path.parent.parent / "mask-hashes.csv").open("a", newline="") as f:
                csv.writer(f).writerow((path.name, digest))
        return digest

    bench.sha = record
    for case in cases:
        for build in ("base", "final"):
            bench.run("pr3", case, build, 0, 0, audit=True)

if __name__ == "__main__":
    verify_fixture()
    fields = "timestamp,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu"
    with (root / "telemetry.csv").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits",
                                    "-lms", "500"], stdout=log)
        try:
            measure()
        finally:
            monitor.terminate()
            monitor.wait()
    audit()
