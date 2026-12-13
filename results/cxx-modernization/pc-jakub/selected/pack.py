"""Check and package this run. Run in the same scratch root as run.py."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
out = Path(__file__).resolve().parent
root = Path.cwd()
sys.path.insert(0, str(root / "src-selected/tools"))
from analyze import summarize_run

commits = {"base": "854fec4c8ad5eed878f4afaa41ee11efd4a31d20",
           "selected": "bd3cf433c9e3a81ecf88dbe84a9a99361085868a"}
product = ("cpu", "sync", "slot1", "slot2", "generic2")
cases = (*product, "pgm", "padded", "eof", "quit")


def write_csv(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compress(name, contents):
    (out / name).write_bytes(gzip.compress(contents, mtime=0))


runs = sorted((json.loads(p.read_text()) for p in (root / "evidence").glob("*/result.json")),
              key=lambda row: row["start"])
assert len(runs) == 118 and len({r["id"] for r in runs}) == 118
assert all(a["end"] <= b["start"] for a, b in zip(runs, runs[1:]))
logs, frame_lines, writer_lines = [], [], [b"run_id,frame_id,warmup,available_ms,ready_ms"]
hash_lines = [b"run_id,file,sha256"]
with (out.parent / "frame-sha256.csv").open(newline="") as f:
    oracles = list(csv.DictReader(f))
for run in runs:
    folder = root / "evidence" / run["id"]
    run["sha"] = commits[run["build"]]
    logs.extend([run["id"].encode(), (folder / "out.log").read_bytes()])
    if run["case"] in product:
        with (folder / "frames.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        stats = summarize_run(rows)
        assert len(rows) == 120 and stats["frames"] == (100 if run["pair"] else 120)
        assert stats["wrong"] == stats["wrong_warmup"] == stats["dropped"] == 0
        assert math.isclose(run["fps"], stats["fps_throughput"]) and math.isclose(run["p95_ms"], stats["p95"])
        lines = (folder / "frames.csv").read_bytes().splitlines()
        if not frame_lines:
            frame_lines.append(lines[0])
        assert frame_lines[0] == lines[0]
        frame_lines.extend(lines[1:])
        if not run["pair"]:
            key = "r2_sha256" if run["case"] == "generic2" else "r3_sha256"
            with (folder / "mask-hashes.csv").open(newline="") as f:
                for (name, digest), oracle in zip(csv.reader(f), oracles, strict=True):
                    assert name == "mask_%06d.pgm" % int(oracle["frame"]) and digest == oracle[key]
                    hash_lines.append(f"{run['id']},{name},{digest}".encode())
    if run["case"] == "padded":
        lines = (folder / "writer.csv").read_bytes().splitlines()[1:]
        assert len(lines) == 120
        writer_lines.extend(run["id"].encode() + b"," + line for line in lines)
assert len(frame_lines) == 8401 and len(writer_lines) == 1441
assert len(hash_lines) == 1201
assert sum(r.get("files_sha_verified", 0) for r in runs) == 4080
write_csv("runs.csv", runs)
compress("frames.csv.gz", b"\n".join(frame_lines) + b"\n")
compress("writer.csv.gz", b"\n".join(writer_lines) + b"\n")
compress("mask-sha256.csv.gz", b"\n".join(hash_lines) + b"\n")
compress("stdout.txt.gz", b"\n".join(logs))
compress("gpu-telemetry.csv.gz", (root / "telemetry.csv").read_bytes())

pairs, summary = [], []
for case in cases:
    timed = [r for r in runs if r["case"] == case and r["pair"]]
    assert len(timed) == 12
    if case in product:
        assert sorted(r["build"] for r in runs if r["case"] == case and not r["pair"]) == sorted(commits)
    metrics = [m for m in ("wall_ms", "p95_ms", "fps", "gpu_ms", "pgm_fps", "t0_first_ready_ms",
                           "quit_to_exit_ms", "shown", "dropped", "live_median_ms", "live_max_ms")
               if timed[0].get(m, "") != ""]
    for metric in metrics:
        values = []
        for n in range(1, 7):
            a, b = timed[(n-1)*2:n*2]
            order = ["base", "selected"] if n % 2 else ["selected", "base"]
            assert [a["build"], b["build"]] == order and a["pair"] == b["pair"] == n
            assert a["position"] == 1 and b["position"] == 2 and runs.index(b) == runs.index(a) + 1
            base, selected = (a, b) if n % 2 else (b, a)
            x, y = base[metric], selected[metric]
            row = dict(case=case, metric=metric, pair=n, first=order[0], base_id=base["id"],
                       selected_id=selected["id"], base=x, selected=y, delta=y-x,
                       pct=100*(y-x)/x if x else None)
            pairs.append(row)
            values.append(row)
        s = dict(case=case, metric=metric)
        for key in ("base", "selected", "delta", "pct"):
            vals = [r[key] for r in values if r[key] is not None]
            for label, fn in (("median", median), ("min", min), ("max", max)):
                s[key+"_"+label] = fn(vals) if vals else None
        s["valid_pct"] = sum(r["pct"] is not None for r in values)
        s["lower_pairs"] = sum(r["delta"] < 0 for r in values)
        s["higher_pairs"] = sum(r["delta"] > 0 for r in values)
        summary.append(s)
write_csv("pairs.csv", pairs)
write_csv("summary.csv", summary)

test_rows, files, binaries = [], [], []
for build, commit in commits.items():
    checkout = root / ("src-" + build)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()
    assert git("rev-parse", "HEAD") == commit and git("status", "--porcelain") == ""
    suite = ET.parse(root / f"ctest-{build}.xml").getroot()
    assert all(int(suite.get(k)) == 0 for k in ("failures", "disabled", "skipped"))
    tests = suite.findall("testcase")
    assert len(tests) == int(suite.get("tests")) == (146 if build == "base" else 147)
    for t in tests:
        assert t.get("status") == "run" and "[  PASSED  ]" in t.findtext("system-out")
        test_rows.append(dict(build=build, name=t.get("name"), seconds=t.get("time"), result="passed"))
    for exe in sorted((root / f"b-{build}").glob("*.exe")):
        binaries.append(dict(build=build, commit=commit, executable=exe.name,
                             sha256=hashlib.sha256(exe.read_bytes()).hexdigest()))
    files.extend([f"{stage}-{build}.log" for stage in ("config", "build", "test")])
    files.extend([f"b-{build}/compile_commands.json", f"ctest-{build}.xml"])
write_csv("tests.csv", test_rows)
write_csv("binaries.csv", binaries)
files.extend(["probe.log", "compiler-fixture/fallback.xml", "inputs.log", "host.log"])
compress("validation.txt.gz", b"\n".join(name.encode() + b"\n" + (root / name).read_bytes() for name in files))
