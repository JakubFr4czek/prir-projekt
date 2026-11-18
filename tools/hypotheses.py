#!/usr/bin/env python3
"""Checks the hypotheses H1 to H5 on a run of scripts/run_experiments.sh, e.g.
`python3 tools/hypotheses.py results/<run>`.

Every comparison uses the median over the runs of a configuration, taken from runs.csv of stages
B, C and D (written by tools/analyze.py) and from mpi.csv of stage E. Each row of hypotheses.csv
states one condition (scene, resolution, radius, rate of frames), the values compared and whether
they support the hypothesis, so that no conclusion loses its measurement conditions.
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

LABELS = {"640x480": "480p", "1280x720": "720p", "1920x1080": "1080p", "3840x2160": "2160p"}


def pixels(size):
    width, height = size.split("x")
    return int(width) * int(height)


def label(size):
    return LABELS.get(size, size)


def load_runs(path):
    """Medians of P95, of the computation FPS, of the throughput and of the P95 queue wait, and the
    wrong frames, of every configuration."""
    groups = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["engine"], row["variant"], row["tile"], int(row["workers"]), float(row["hz"]),
                   row["size"], int(row["radius"]))
            groups[key].append(row)
    result = {}
    def med(rows, field):
        values = [float(r[field]) for r in rows if r[field] not in ("", "None")]
        return median(values) if values else None

    for key, rows in groups.items():
        first = rows[0]
        result[key] = {"p95": med(rows, "p95"), "fps": med(rows, "fps_compute"),
                       "throughput": med(rows, "fps_throughput"), "wait_p95": med(rows, "wait_p95"),
                       "wrong": sum(int(r["wrong"]) for r in rows), "runs": len(rows),
                       "filters": f'sigma={first["sigma"]}, r={first["radius"]}, T={first["threshold"]}'}
    return result


def pick(runs, engine, variant, workers, hz, size, radius):
    """The configuration with these settings whatever its tile, which is the default one in B and D."""
    for key, value in runs.items():
        if key[:2] == (engine, variant) and key[3:] == (workers, hz, size, radius):
            return value
    return None


def scene_of(manifest):
    """Name of the scene a stage measured, as its manifest gives it."""
    match = re.search(r"(?:scene=|/experiments/)(\w+)", manifest.read_text())
    return match.group(1) if match else "?"


def sizes_of(runs):
    return sorted({key[5] for key in runs}, key=pixels)


def ms(x):
    return f"{x:.3f} ms"


def kernel_ms(config):
    """Mean computation time of a frame; with one slot it is 1000 / computation FPS."""
    return 1000 / config["fps"]


def h1_h2(runs, scene, rows):
    for size in sizes_of(runs):
        def cuda(variant):
            return pick(runs, "cuda", variant, 1, 0.0, size, 3)
        r, s = cuda("R"), cuda("S")
        if not s:
            continue
        condition = f"{scene} {label(size)}, {s['filters']}, max throughput, 1 slot, {s['runs']} runs"
        if r:
            rows.append(["H1", condition, "S vs R",
                         f"P95 {ms(s['p95'])} vs {ms(r['p95'])}, wrong frames {s['wrong']} and {r['wrong']}",
                         "supported" if s["p95"] < r["p95"] else "rejected"])
        for variant in ("F1", "F2"):
            f = cuda(variant)
            if not f:
                continue
            ok = kernel_ms(f) < kernel_ms(s) and f["p95"] < s["p95"] and f["wrong"] == 0
            rows.append(["H2", condition, f"{variant} vs S",
                         f"kernels {ms(kernel_ms(f))} vs {ms(kernel_ms(s))}, P95 {ms(f['p95'])} vs "
                         f"{ms(s['p95'])}, wrong frames {f['wrong']}",
                         "supported" if ok else "rejected"])


def h3(runs, scene, rows):
    for size in sizes_of(runs):
        for radius in sorted({key[6] for key in runs}):
            def tiles(variant):
                return {key[2]: v for key, v in runs.items()
                        if key[1] == variant and key[5] == size and key[6] == radius}
            f2, f3 = tiles("F2"), tiles("F3")
            if not (f2 and f3):
                continue
            best = max(f2, key=lambda tile: f2[tile]["fps"])
            for tile, v in sorted(f3.items()):
                fastest = f2[best]
                condition = f"{scene} {label(size)}, {v['filters']}, max throughput, 1 slot, {v['runs']} runs"
                rows.append(["H3", condition,
                             f"F3 {tile} vs fastest F2 ({best})",
                             f"kernels {ms(kernel_ms(v))} vs {ms(kernel_ms(fastest))}, "
                             f"P95 {ms(v['p95'])} vs {ms(fastest['p95'])}, wrong frames {v['wrong']}",
                             "F3 loses" if kernel_ms(v) > kernel_ms(fastest) else "F3 wins"])


def h4(runs, scene, rows):
    for size in sizes_of(runs):
        for hz in sorted({key[4] for key in runs}):
            one = pick(runs, "cuda", "S", 1, hz, size, 3)
            if not one:
                continue
            rate = "max throughput" if hz == 0 else f"camera {hz:g} Hz"
            for slots in (2, 3):
                more = pick(runs, "cuda", "S", slots, hz, size, 3)
                if not more:
                    continue
                # The throughput counts the transfers too, so it is comparable between any numbers of
                # slots. Under the camera emulation it only follows the camera, so P95 is compared,
                # with the queue wait; at maximum rate a frame is available only when a slot is free,
                # so it never waits in the queue.
                if hz == 0:
                    values = (f"FPS {more['throughput']:.0f} vs {one['throughput']:.0f}, "
                              f"P95 {ms(more['p95'])} vs {ms(one['p95'])}")
                    verdict = "FPS higher" if more["throughput"] > one["throughput"] else "FPS not higher"
                else:
                    values = (f"P95 {ms(more['p95'])} vs {ms(one['p95'])}, "
                              f"P95 queue wait {ms(more['wait_p95'])} vs {ms(one['wait_p95'])}")
                    verdict = "P95 lower" if more["p95"] < one["p95"] else "P95 not lower"
                condition = f"{scene} {label(size)}, S, {more['filters']}, {rate}, {more['runs']} runs"
                rows.append(["H4", condition,
                             f"{slots} slots vs 1", f"{values}, wrong frames {more['wrong']}", verdict])


def h5(path, scene, rows):
    """Speedup and efficiency of the batch; the limit is where the efficiency drops below 0.8."""
    batches = defaultdict(list)
    identical = True
    frames = ""
    with open(path) as f:
        for row in csv.DictReader(f):
            batches[int(row["processes"])].append(float(row["batch_s"]))
            identical &= row["identical_masks"] == "yes"
            frames = row["frames"]
    condition = f"{scene} 1080p, sigma=1, r=3, T=100, batch of {frames} frames, 1 node"
    if 1 not in batches:
        rows.append(["H5", condition, "-", "no run with 1 process to compare with", "not checked"])
        return
    t1 = median(batches[1])
    limit = None
    for p in sorted(batches):
        tp = median(batches[p])
        speedup = t1 / tp
        if limit is None and speedup / p < 0.8:
            limit = p
        rows.append(["H5", f"{condition}, {len(batches[p])} runs", f"{p} processes vs 1",
                     f"batch {tp:.3f} s vs {t1:.3f} s, speedup {speedup:.2f}, efficiency {speedup / p:.2f}, "
                     f"masks identical: {'yes' if identical else 'NO'}",
                     "reference" if p == 1 else f"speedup {speedup:.2f}"])
    rows.append(["H5", condition, "limit of the speedup",
                 f"processes measured: {', '.join(str(p) for p in sorted(batches))}",
                 f"efficiency below 0.8 from {limit} processes" if limit else
                 "efficiency at least 0.8 up to the largest count"])


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: hypotheses.py <run directory>")
    run_dir = Path(sys.argv[1])
    rows = []
    for runs_csv in sorted(run_dir.glob("B/*/runs.csv")):
        h1_h2(load_runs(runs_csv), runs_csv.parent.name, rows)
    if (run_dir / "C" / "runs.csv").exists():
        h3(load_runs(run_dir / "C" / "runs.csv"), scene_of(run_dir / "C" / "manifest.txt"), rows)
    if (run_dir / "D" / "runs.csv").exists():
        h4(load_runs(run_dir / "D" / "runs.csv"), scene_of(run_dir / "D" / "manifest.txt"), rows)
    if (run_dir / "E" / "mpi.csv").exists():
        h5(run_dir / "E" / "mpi.csv", scene_of(run_dir / "E" / "manifest.txt"), rows)
    rows.sort(key=lambda row: row[0])  # stable, so each hypothesis keeps the order of its conditions
    with open(run_dir / "hypotheses.csv", "w", newline="") as f:
        csv.writer(f).writerows([["hypothesis", "condition", "comparison", "values", "verdict"]] + rows)
    for row in rows:
        print(" | ".join(row))


if __name__ == "__main__":
    main()
