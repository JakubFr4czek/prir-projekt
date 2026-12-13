#!/usr/bin/env python3
"""Summarizes a directory with the per-frame CSV of a measurement run, made by
scripts/run_measurements.sh or by a stage of scripts/run_experiments.sh, e.g.
`python3 tools/analyze.py results/<run>` or `python3 tools/analyze.py results/<run>/B/crowd_run`.

Every run (one row of frames.csv per frame) gives P50, P95, maximum latency, the computation FPS,
the throughput of the whole run, the P95 of the queue wait and the number of late frames; warm-up
frames are left out, except that wrong masks among them are counted separately. These values are
saved per run as runs.csv. Runs of the same configuration (engine, variant, tile, workers, rate of
frames, size and filter settings) are then summarized by the median and the range (min..max) of
those values; the range is not a confidence interval. The pipeline FPS comes from pipeline.csv. The
result is printed and saved as summary.csv.
"""

import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def p95(latency_ms):
    # Element number ceil(0.95 N) after sorting, the definition used throughout the project; the
    # default method of NumPy interpolates instead.
    return float(np.percentile(latency_ms, 95, method="inverted_cdf"))


def summarize_run(rows):
    measured = [r for r in rows if r["warmup"] == "0"]
    latency = np.array([float(r["latency_ms"]) for r in measured])
    first = rows[0]
    hz = float(first["hz"])
    # Throughput of the whole run, transfers and host work included, which is comparable between any
    # numbers of slots. Under camera emulation it only repeats the camera rate, so it is not given.
    span_ms = max(float(r["ready_ms"]) for r in measured) - min(float(r["available_ms"]) for r in measured)
    throughput = 1000 * len(measured) / span_ms if hz == 0 else None
    # Frames that overlap in time (several GPU slots) must not have their computation times added
    # up; then the computation FPS is the throughput.
    overlapping = first["engine"] == "cuda" and int(first["workers"]) > 1
    if not overlapping:
        fps_basis, fps_compute = "sum_C", 1000 * len(measured) / sum(float(r["compute_ms"]) for r in measured)
    else:
        fps_basis, fps_compute = ("span", throughput) if hz == 0 else ("-", None)
    # Older runs have no queue column.
    wait = np.array([float(r.get("wait_ms") or 0) for r in measured])
    return {
        "frames": len(measured),
        "p50": float(np.percentile(latency, 50, method="inverted_cdf")),
        "p95": p95(latency),
        "max": float(latency.max()),
        "fps_compute": fps_compute,
        "fps_basis": fps_basis,
        "fps_throughput": throughput,
        "wait_p95": p95(wait),
        "late": int((latency > 1000 / hz).sum()) if hz > 0 else 0,
        "wrong": sum(int(r["diff_pixels"]) > 0 for r in measured),
        "wrong_warmup": sum(int(r["diff_pixels"]) > 0 for r in rows if r["warmup"] != "0"),
        "dropped": sum(int(r["dropped"]) for r in measured),
        "first_ms": float(first["latency_ms"]),
    }


KEY_FIELDS = ["engine", "variant", "tile", "workers", "hz", "size", "sigma", "radius", "threshold"]
RUN_FIELDS = ["frames", "p50", "p95", "max", "fps_compute", "fps_basis", "fps_throughput", "wait_p95", "late",
              "wrong", "wrong_warmup", "dropped", "first_ms"]


def describe(values):
    if any(v is None for v in values):
        return "-"
    values = np.array(values)
    return f"{np.median(values):.3f} [{values.min():.3f}..{values.max():.3f}]"


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: analyze.py <run directory>")
    run_dir = Path(sys.argv[1])
    frames_csv = next((p for p in [run_dir / "frames.csv.gz", run_dir / "frames.csv"] if p.exists()), None)
    if frames_csv is None:
        sys.exit(f"{run_dir}: no frames.csv(.gz)")

    runs = defaultdict(list)
    with open_text(frames_csv) as f:
        for row in csv.DictReader(f):
            runs[row["run_id"]].append(row)

    configs = defaultdict(list)
    per_run = []
    for run_id, rows in runs.items():
        r = rows[0]
        # Runs older than the tile column have no tile and are shown with "-".
        key = (r["engine"], r["variant"] or "-", r.get("tile") or "-", r["workers"], r["hz"],
               f'{r["width"]}x{r["height"]}', r["sigma"], r["radius"], r["threshold"])
        summary = summarize_run(rows)
        configs[key].append(summary)
        per_run.append([run_id, *key] + [summary[k] for k in RUN_FIELDS])

    with open(run_dir / "runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", *KEY_FIELDS, *RUN_FIELDS])
        writer.writerows(per_run)

    header = [*KEY_FIELDS, "runs", "frames_per_run", "p50_ms", "p95_ms", "max_ms", "fps_compute", "fps_basis",
              "fps_throughput", "wait_p95_ms", "late_frames", "wrong_frames", "wrong_warmup_frames",
              "dropped", "first_frame_ms"]
    table = []
    # Camera rate first, then the image size and the radius, then the configuration.
    def order(key):
        width, height = key[5].split("x")
        return float(key[4]), int(width) * int(height), int(key[7]), key[0], key[1], key[2], int(key[3])

    for key in sorted(configs, key=order):
        s = configs[key]
        table.append(list(key) + [len(s), s[0]["frames"], describe([x["p50"] for x in s]),
                                  describe([x["p95"] for x in s]), describe([x["max"] for x in s]),
                                  describe([x["fps_compute"] for x in s]), s[0]["fps_basis"],
                                  describe([x["fps_throughput"] for x in s]),
                                  describe([x["wait_p95"] for x in s]),
                                  sum(x["late"] for x in s), sum(x["wrong"] for x in s),
                                  sum(x["wrong_warmup"] for x in s), sum(x["dropped"] for x in s),
                                  describe([x["first_ms"] for x in s])])

    pipeline_csv = run_dir / "pipeline.csv"
    pipeline = defaultdict(list)
    if pipeline_csv.exists():
        with open(pipeline_csv) as f:
            for row in csv.DictReader(f):
                pipeline[(row["engine"], row["variant"] or "-")].append(float(row["fps"]))

    with open(run_dir / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(table)
        writer.writerow([])
        writer.writerow(["engine", "variant", "runs", "fps_pipeline"])
        for (engine, variant), fps in sorted(pipeline.items()):
            writer.writerow([engine, variant, len(fps), describe(fps)])

    print("Latency in ms and FPS: median [min..max] over the runs of each configuration")
    for row in [header] + table:
        print("  ".join(str(x) for x in row))
    print("\nWhole pipeline (video in, masks and overlay video out): FPS median [min..max]")
    for (engine, variant), fps in sorted(pipeline.items()):
        print(f"{engine} {variant}: {describe(fps)} over {len(fps)} runs")


if __name__ == "__main__":
    main()
