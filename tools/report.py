#!/usr/bin/env python3
"""Makes the figures and tables of the final report from a run of scripts/run_experiments.sh, e.g.
`python3 tools/report.py results/<run> report`.

The figures are saved as PNG files in <report>/figures and the tables are printed as Markdown, ready
to be pasted into the report. Every value is the median over the runs of a configuration, as in
tools/analyze.py; latencies are read from the per-frame CSV, so that the distributions and the
frame-by-frame times can be drawn. The main scene is the one measured in every stage.
"""

import csv
import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

MAIN_SCENE = "crowd_run"  # replaced in main() by the main scene named in the manifest of stage B
LABELS = {"640x480": "480p", "1280x720": "720p", "1920x1080": "1080p", "3840x2160": "2160p"}
SIZES = list(LABELS)

# A fixed color per configuration, in the order of a validated categorical palette, so that one
# engine has the same color in every figure.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ENGINE_COLORS = {"seq": PALETTE[0], "omp": PALETTE[1], "R": PALETTE[2], "S": PALETTE[3], "F1": PALETTE[4],
                 "F2": PALETTE[5], "F3": PALETTE[6]}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        "figure.dpi": 150, "axes.axisbelow": True,
    })


def plain_log_axis(axis):
    """Log scale with ticks written as plain numbers (0.5, 1, 2) rather than powers of ten."""
    axis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return list(csv.DictReader(f))


def label(size):
    return LABELS.get(size, size)


def name_of(row):
    """Short name of a configuration: seq, omp or the CUDA variant."""
    return row["variant"] if row["engine"] == "cuda" else row["engine"]


def runs_by_config(rows, *fields):
    """Rows grouped by the values of the fields; the key is one value for one field, else a tuple."""
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[f] for f in fields)
        groups[key if len(fields) > 1 else key[0]].append(row)
    return groups


def med(rows, field):
    values = [float(r[field]) for r in rows if r[field] not in ("", "None")]
    return median(values) if values else None


def span(rows, field):
    values = [float(r[field]) for r in rows]
    return min(values), max(values)


def fmt(x, digits=2):
    return "–" if x is None else f"{x:,.{digits}f}".replace(",", " ")


def fmt_fps(x):
    """Frame rates span from a few to thousands, so the small ones keep their decimals."""
    return fmt(x, 1 if x is not None and x < 100 else 0)


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# --- Tables -----------------------------------------------------------------------------------

def differing_pixels(frames_csv, *fields):
    """Differing pixels of the measured frames, summed per configuration given by the fields."""
    total = defaultdict(int)
    for row in read_csv(frames_csv):
        if row["warmup"] == "0":
            total[tuple(row[f] for f in fields)] += int(row["diff_pixels"])
    return total


def main_table(run_dir):
    """Stage B of the main scene, with the pipeline FPS of stage F and two slots of stage D. The
    computation FPS follows the definition of the measurements: 1000 N / sum of C_i for one slot,
    which counts the kernels only, and N / duration of the run for overlapping slots; the
    throughput counts the whole run in every row, so that the rows can be compared."""
    b_dir, d_dir = run_dir / "B" / MAIN_SCENE, run_dir / "D"
    groups = runs_by_config(read_csv(b_dir / "runs.csv"), "engine", "variant", "size")
    slots = runs_by_config(read_csv(d_dir / "runs.csv"), "workers", "hz", "size")
    main_rows = [r for r in read_csv(run_dir / "F" / "pipeline.csv") if r["scene"] == MAIN_SCENE]
    pipeline = runs_by_config(main_rows, "engine", "variant", "resolution")
    diff_b = differing_pixels(b_dir / "frames.csv.gz", "engine", "variant", "width", "height")
    diff_d = differing_pixels(d_dir / "frames.csv.gz", "workers", "hz", "width", "height")

    def row(name, size, g, fps_pipeline, diff, resources):
        low, high = span(g, "p95")
        p95 = f"{fmt(med(g, 'p95'), 3)} ({fmt(low, 3)}–{fmt(high, 3)})"
        return [name, label(size), fmt_fps(med(g, "fps_compute")), fmt_fps(med(g, "fps_throughput")),
                fmt(fps_pipeline, 1), fmt(med(g, "p50"), 3), p95, diff, resources]

    out = []
    for size in SIZES:
        width, height = size.split("x")
        for engine, variant in [("seq", "-"), ("omp", "-"), ("cuda", "R"), ("cuda", "S"), ("cuda", "F1"),
                                ("cuda", "F2"), ("cuda", "F3")]:
            g = groups.get((engine, variant, size))
            if not g:
                continue
            csv_variant = "" if variant == "-" else variant
            name = f"CUDA {variant}" if engine == "cuda" else engine
            resources = {"seq": "1 thread", "omp": f'{g[0]["workers"]} threads'}.get(engine, "1 slot")
            fps_pipeline = med(pipeline.get((engine, csv_variant, label(size)), []), "fps")
            diff = diff_b[(engine, csv_variant, width, height)]
            out.append(row(name, size, g, fps_pipeline, diff, resources))
        two = slots.get(("2", "0", size))
        if two:
            out.append(row("CUDA S, overlap", size, two, None, diff_d[("2", "0", width, height)], "2 slots"))
    return markdown(["Variant", "Resolution", "Compute FPS", "Throughput FPS", "Pipeline FPS",
                     "Mask P50 [ms]", "Mask P95 [ms] (range)", "Differing pixels", "Resources"], out)


def mpi_table(run_dir):
    rows = read_csv(run_dir / "E" / "mpi.csv")
    by_p = runs_by_config(rows, "processes")
    t1 = med(by_p["1"], "batch_s")
    out = []
    for p in sorted(by_p, key=int):
        tp = med(by_p[p], "batch_s")
        out.append([p, by_p[p][0]["nodes"], by_p[p][0]["frames"], fmt(tp, 3), fmt(med(by_p[p], "fps"), 1),
                    fmt(t1 / tp, 2), fmt(t1 / tp / int(p), 2),
                    "yes" if all(r["identical_masks"] == "yes" for r in by_p[p]) else "NO"])
    return markdown(["Processes", "Nodes", "Frames", "Batch time [s]", "FPS", "Speedup", "Efficiency",
                     "Masks identical"], out)


def size_order(size):
    return SIZES.index(size) if size in SIZES else len(SIZES)


def fusion_table(run_dir):
    groups = runs_by_config(read_csv(run_dir / "C" / "runs.csv"), "size", "radius", "variant", "tile")
    out = []
    for key in sorted(groups, key=lambda k: (size_order(k[0]), int(k[1]), k[2], k[3])):
        size, radius, variant, tile = key
        g = groups[key]
        out.append([label(size), radius, variant, tile, fmt(1000 / med(g, "fps_compute"), 3),
                    fmt(med(g, "p95"), 3), sum(int(r["wrong"]) for r in g)])
    return markdown(["Resolution", "Radius", "Variant", "Tile", "Kernels [ms]", "P95 [ms]", "Wrong frames"],
                    out)


def slots_table(run_dir):
    """The queue wait is the time from a frame being available until its upload starts."""
    groups = runs_by_config(read_csv(run_dir / "D" / "runs.csv"), "size", "hz", "workers")
    out = []
    for key in sorted(groups, key=lambda k: (size_order(k[0]), float(k[1]), int(k[2]))):
        size, hz, workers = key
        g = groups[key]
        out.append([label(size), "max" if hz == "0" else f"{hz} Hz", workers,
                    fmt_fps(med(g, "fps_throughput")) if hz == "0" else "–", fmt(med(g, "p50"), 3),
                    fmt(med(g, "p95"), 3), fmt(med(g, "max"), 3), fmt(med(g, "wait_p95"), 3),
                    sum(int(r["late"]) for r in g), sum(int(r["wrong"]) for r in g)])
    return markdown(["Resolution", "Frame rate", "Slots", "Throughput FPS", "P50 [ms]", "P95 [ms]",
                     "Max [ms]", "Queue wait P95 [ms]", "Late frames", "Wrong frames"], out)


def pipeline_table(run_dir):
    """Share of every phase in the time of the whole program; "other" is opening the video."""
    groups = runs_by_config(read_csv(run_dir / "F" / "pipeline.csv"), "scene", "resolution", "engine",
                            "variant")
    order = ["480p", "720p", "1080p", "2160p"]
    out = []
    for key in sorted(groups, key=lambda k: (k[0], order.index(k[1]), k[2], k[3])):
        scene, res, engine, variant = key
        g = groups[key]
        wall = med(g, "wall_s")
        shares = [med(g, f) / wall * 100 for f in ("decode_s", "engine_s", "masks_s", "overlay_s")]
        out.append([scene, res, f"{engine} {variant}".strip(), fmt(med(g, "fps"), 1)] +
                   [fmt(x, 0) for x in shares] + [fmt(max(0.0, 100 - sum(shares)), 0)])
    return markdown(["Scene", "Resolution", "Engine", "Pipeline FPS", "Decode %", "Engine %", "Masks %",
                     "Overlay video %", "Other %"], out)


def scenes_table(run_dir):
    """P95 of every scene, which shows whether the content of the picture changes the times."""
    out = []
    for runs_csv in sorted(run_dir.glob("B/*/runs.csv")):
        groups = runs_by_config(read_csv(runs_csv), "engine", "variant", "size")
        for size in SIZES:
            row = [runs_csv.parent.name, label(size)]
            for engine, variant in [("seq", "-"), ("omp", "-"), ("cuda", "S"), ("cuda", "F3")]:
                row.append(fmt(med(groups.get((engine, variant, size), []), "p95"), 3))
            out.append(row)
    return markdown(["Scene", "Resolution", "seq P95", "omp P95", "CUDA S P95", "CUDA F3 P95"], out)


# --- Figures ----------------------------------------------------------------------------------

def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_p95_resolution(run_dir, out):
    groups = runs_by_config(read_csv(run_dir / "B" / MAIN_SCENE / "runs.csv"), "engine", "variant", "size")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(SIZES))
    for variant in ("S", "F1", "F2", "F3"):
        g = [groups[("cuda", variant, s)] for s in SIZES]
        y = np.array([med(r, "p95") for r in g])
        lo = y - np.array([span(r, "p95")[0] for r in g])
        hi = np.array([span(r, "p95")[1] for r in g]) - y
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", color=ENGINE_COLORS[variant], label=variant, capsize=3)
    ax.set_xticks(x, [label(s) for s in SIZES])
    ax.set_yscale("log")
    plain_log_axis(ax.yaxis)
    ax.set_xlabel("Resolution")
    ax.set_ylabel("Mask latency P95 [ms]")
    ax.set_title("P95 of the CUDA variants by resolution")
    ax.legend(loc="upper left")
    save(fig, out / "p95_resolution.png")


def fig_fusion_radius(run_dir, out):
    groups = runs_by_config(read_csv(run_dir / "C" / "runs.csv"), "size", "variant", "tile", "radius")
    sizes = sorted({k[0] for k in groups}, key=SIZES.index)
    radii = sorted({int(k[3]) for k in groups})
    fig, axes = plt.subplots(1, len(sizes), figsize=(9, 3.6))
    for ax, size in zip(np.atleast_1d(axes), sizes):
        def kernels(variant, tile):
            return [1000 / med(groups[(size, variant, tile, str(r))], "fps_compute") for r in radii]
        tiles = sorted({k[2] for k in groups if k[1] == "F3"})
        mean_f3 = {t: np.mean(kernels("F3", t)) for t in tiles}
        mean_f2 = {t: np.mean(kernels("F2", t)) for t in tiles}
        best_f2 = min(mean_f2, key=mean_f2.get)
        best_f3, worst_f3 = min(mean_f3, key=mean_f3.get), max(mean_f3, key=mean_f3.get)
        series = [("S", kernels("S", "-"), ENGINE_COLORS["S"], "-"),
                  (f"F2 {best_f2}", kernels("F2", best_f2), ENGINE_COLORS["F2"], "-"),
                  (f"F3 {best_f3}", kernels("F3", best_f3), ENGINE_COLORS["F3"], "-"),
                  (f"F3 {worst_f3}", kernels("F3", worst_f3), ENGINE_COLORS["F3"], "--")]
        for name, y, color, dash in series:
            ax.plot(radii, y, marker="o", color=color, linestyle=dash, label=name)
        ax.set_xticks(radii)
        ax.set_xlabel("Blur radius r")
        ax.set_ylabel("Kernel time per frame [ms]")
        ax.set_title(f"{label(size)}")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.suptitle("Fusion and the blur radius: S, the fastest F2 tile, the fastest and slowest F3 tile",
                 fontsize=10, color=INK)
    save(fig, out / "fusion_radius.png")


def fig_slots(run_dir, out):
    groups = runs_by_config(read_csv(run_dir / "D" / "runs.csv"), "size", "hz", "workers")
    sizes = sorted({k[0] for k in groups}, key=SIZES.index)
    slots = [1, 2, 3]
    fig, axes = plt.subplots(1, 1 + len(sizes), figsize=(11, 3.6))
    ax = axes[0]
    for i, size in enumerate(sizes):
        ax.plot(slots, [med(groups[(size, "0", str(s))], "fps_throughput") for s in slots], marker="o",
                color=PALETTE[i], label=label(size))
    ax.set_xticks(slots)
    ax.set_xlabel("Slots")
    ax.set_ylabel("Frames per second")
    ax.set_title("Throughput, maximum rate")
    ax.set_ylim(bottom=0)
    ax.legend()
    for ax, size in zip(axes[1:], sizes):
        for i, hz in enumerate(["0", "30", "60"]):
            ax.plot(slots, [med(groups[(size, hz, str(s))], "p95") for s in slots], marker="o",
                    color=PALETTE[i], label="maximum rate" if hz == "0" else f"camera {hz} Hz")
        ax.set_xticks(slots)
        ax.set_xlabel("Slots")
        ax.set_ylabel("Mask latency P95 [ms]")
        ax.set_title(f"P95 at {label(size)}")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    save(fig, out / "slots.png")


def per_frame(run_dir, size):
    """Latencies of the measured frames of the first run of every configuration of stage B."""
    width, height = size.split("x")
    first = {}
    for row in read_csv(run_dir / "B" / MAIN_SCENE / "frames.csv.gz"):
        if row["width"] != width or row["height"] != height or not row["run_id"].endswith("-r1"):
            continue
        first.setdefault(name_of(row), []).append(row)
    return first


def fig_latency_distribution(first, size, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name in ["seq", "omp", "R", "S", "F1", "F2", "F3"]:
        if name not in first:
            continue
        lat = np.sort([float(r["latency_ms"]) for r in first[name] if r["warmup"] == "0"])
        share = np.arange(1, len(lat) + 1) / len(lat)
        ax.step(lat, share, where="post", color=ENGINE_COLORS[name], label=name)
    ax.axhline(0.95, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("P95", (ax.get_xlim()[0], 0.95), xytext=(4, 3), textcoords="offset points", color=MUTED,
                fontsize=8)
    ax.set_xscale("log")
    plain_log_axis(ax.xaxis)
    ax.set_xlabel("Mask latency [ms]")
    ax.set_ylabel("Share of frames")
    ax.set_title(f"Distribution of the latency, {label(size)}, one run of 1000 frames")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    save(fig, out / "latency_distribution.png")


def fig_frame_times(first, size, out):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name in ["seq", "omp", "S", "F3"]:
        if name not in first:
            continue
        rows = first[name]
        ax.plot([int(r["frame_id"]) for r in rows], [float(r["latency_ms"]) for r in rows], linewidth=1,
                color=ENGINE_COLORS[name], label=name)
    warmup = sum(r["warmup"] == "1" for r in first["seq"])
    ax.axvspan(0, warmup, color=GRID, alpha=0.6, linewidth=0, label="warm-up")
    ax.set_yscale("log")
    plain_log_axis(ax.yaxis)
    ax.set_xlabel("Frame in processing order")
    ax.set_ylabel("Mask latency [ms]")
    ax.set_title(f"Latency of every frame, {label(size)}, one run")
    ax.legend(ncol=5, fontsize=8, loc="center right")
    save(fig, out / "frame_times.png")


def fig_mpi(run_dir, out):
    by_p = runs_by_config(read_csv(run_dir / "E" / "mpi.csv"), "processes")
    procs = sorted(int(p) for p in by_p)
    t1 = med(by_p["1"], "batch_s")
    speedup = [t1 / med(by_p[str(p)], "batch_s") for p in procs]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(procs, procs, color=MUTED, linewidth=1, linestyle="--", label="ideal")
    ax.plot(procs, speedup, marker="o", color=PALETTE[0], label="measured")
    for p, s in zip(procs, speedup):
        ax.annotate(f"{s:.2f}", (p, s), xytext=(0, -14), textcoords="offset points", ha="center", color=INK,
                    fontsize=8)
    ax.set_xticks(procs)
    ax.set_xlabel("MPI processes")
    ax.set_ylabel("Speedup of the batch")
    ax.set_title("MPI speedup, 1080p batch")
    ax.legend()
    save(fig, out / "mpi_speedup.png")


def fig_pipeline_phases(run_dir, out):
    groups = runs_by_config([r for r in read_csv(run_dir / "F" / "pipeline.csv") if r["scene"] == MAIN_SCENE],
                            "resolution", "engine", "variant")
    phases = [("decode_s", "decode"), ("engine_s", "engine"), ("masks_s", "mask files"),
              ("overlay_s", "overlay video")]
    names = [("seq", ""), ("omp", ""), ("cuda", "S"), ("cuda", "F3")]
    resolutions = ["1080p", "2160p"]
    fig, axes = plt.subplots(1, len(resolutions), figsize=(10, 3.6), sharey=True)
    for ax, res in zip(axes, resolutions):
        labels = [f"{e} {v}".strip() for e, v in names]
        left = np.zeros(len(names))
        for i, (field, title) in enumerate(phases):
            runs = [groups[(res, e, v)] for e, v in names]
            per_frame_ms = np.array([med(g, field) * 1000 / int(g[0]["frames"]) for g in runs])
            ax.barh(labels, per_frame_ms, left=left, color=PALETTE[i], label=title, edgecolor="#fcfcfb",
                    linewidth=2)
            left += per_frame_ms
        ax.set_xlabel("Time per frame [ms]")
        ax.set_title(f"Whole program, {res}")
        ax.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(phases), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "pipeline_phases.png")
    plt.close(fig)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: report.py <run directory> <report directory>")
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[2]) / "figures"
    global MAIN_SCENE
    match = re.search(r"main_scene=(\w+)", (run_dir / "B" / "manifest.txt").read_text())
    MAIN_SCENE = match.group(1) if match else MAIN_SCENE
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig_p95_resolution(run_dir, out)
    fig_fusion_radius(run_dir, out)
    fig_slots(run_dir, out)
    first = per_frame(run_dir, "1920x1080")
    fig_latency_distribution(first, "1920x1080", out)
    fig_frame_times(first, "1920x1080", out)
    fig_mpi(run_dir, out)
    fig_pipeline_phases(run_dir, out)
    for title, table in [("Main table", main_table), ("MPI", mpi_table), ("Fusion", fusion_table),
                         ("Slots", slots_table), ("Whole program", pipeline_table), ("Scenes", scenes_table)]:
        print(f"## {title}\n\n{table(run_dir)}\n")


if __name__ == "__main__":
    main()
