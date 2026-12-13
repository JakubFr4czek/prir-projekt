# PC-Jakub CUDA style baseline

> **Scope:** these runs compare `eb3b864` with `4dd5b54`, before `main` gained the bulk copies of packed frames (`dc52ba4`, PR #2). The branch later merged `main`; the merged revision was not benchmarked here. The cleanup changes only names and formatting, and the [PR #2 measurements](../../perf-experiments/pc-jakub/manifest.md) cover the copy path.

On 2026-11-24, the two revisions of `JakubFr4czek/prir-projekt-private` processed the same 120 grayscale frames and compared every pixel with one set of sequential masks. All 7,200 CUDA masks matched, including the 1,200 warmup masks. All 60 processes succeeded.

| Revision | Git commit | SHA-256 of measured pipeline_cuda.exe |
| --- | --- | --- |
| Original | `eb3b8640b84aa14712607e1d76a9847335fe4ec7` | `2d6b771bb5550a7a7d700c6d2441a139b0605954b357bc59c54ab3df66d32352` |
| Cleanup | `4dd5b54510cf40c22255658a0316e1e2f6852c06` | `fcf1293ed680c1da53f88a5e6e99f7645cdcf600a7863d1ebd739fb7db2e0ab9` |

## Machine and build

PC-Jakub ran Windows x64 build 26300.9974 on an Intel Core i5-13600K. CUDA device 0 was an NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB, one reported copy engine, WDDM with an active display, driver 621.35. The benchmark used the existing GPU power and clock settings. The reported power limit was 233.20 W. The harness issued no clock or power control commands.

Both executables were built from their respective commits in separate clean build directories, using Visual Studio 2022 Build Tools x64, MSVC 19.44.35230.0, NVCC 12.9.86, CMake 3.31.6-msvc6, Ninja 1.12.1 and local GoogleTest 1.18.0. The feature flags, compiler selections, architecture and Release flags matched the previous scratch build. From a VS x64 developer prompt with this CUDA toolkit's bin directory on PATH, configure each revision with the command below. Replace SOURCE, BUILD and GTEST with local paths.

```text
cmake -S SOURCE -B BUILD -G Ninja -DCMAKE_BUILD_TYPE=Release -DPIPELINE_WITH_CUDA=ON -DPIPELINE_CUDA_ARCH=89 -DCMAKE_CUDA_ARCHITECTURES=89 -DPIPELINE_WITH_OPENMP=OFF -DPIPELINE_WITH_MPI=OFF -DPIPELINE_WITH_VIDEO=OFF -DPIPELINE_WITH_LIVE=OFF -DBUILD_TESTING=ON -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=GTEST
cmake --build BUILD --target pipeline pipeline_cuda
```

CUDA used C++17, compute_89 and sm_89, host options /EHsc /O2 /Ob2 /MD and NDEBUG. Host C++ also used C++17, /EHsc /O2 /Ob2 /MD and NDEBUG.

## Input and reference

Run this Python recipe in an empty working directory. The benchmark used Python 3.14.3 and NumPy 2.4.4. Each P5 file contains a moving disk over a checkerboard, a ramp and a deterministic texture. Integer coordinates begin at the top left. Each run processes frames 0 through 119 in filename order, once each.

```python
from pathlib import Path
import numpy as np

out = Path("frames")
out.mkdir(exist_ok=True)
y, x = np.ogrid[:1080, :1920]
for t in range(120):
    checker = ((x + 3*t)//57 + (y + 2*t)//41) % 2
    texture = ((x ^ y) + 7*t) % 29
    ramp = (x + 2*y + 5*t) % 83
    pixels = (17 + 85*checker + texture + ramp).astype("uint8")
    disk = (x - (160 + 12*t))**2 + (y - (240 + 4*t))**2 < 117**2
    pixels[disk] = 245
    (out / f"frame_{t:06d}.pgm").write_bytes(b"P5\n1920 1080\n255\n" + pixels.tobytes())
```

Create the reference once with the original revision's CPU sequential engine. Its pipeline.exe SHA-256 was `4497caf646fc52ea40e5c181f78903d97b6680cfd4efa178fb3cc7ab5809c92d`.

```text
ORIGINAL_BUILD/pipeline.exe --engine seq --input frames --output reference --sigma 1 --radius 3 --threshold 100
```

Verify each directory by hashing the concatenated complete PGM files, including headers, in ascending filename order. The input SHA-256 was `ae7120a1e3ec129bd3ceefc4754b8b64979b1289572ac5c1c3d5602b414d7b73`. The reference SHA-256 was `4785c29ab312e66c7cab67b183c76763482df2be8b01ea6bff120b65e9fb18a4`. Every reference contained both 0 and 255, with 377,910 to 386,811 foreground pixels per mask.

## Measurement

Run the original revision first, then the cleanup. For each revision, launch a fresh process for each configuration in each of five rounds. Round one uses R/1, S/1, F1/1, F2/1, F3/1, F3/2 in that order (variant/slots). Rotate the list left by one more position per round. Both revisions used the same order and the same directories. The tile option applies to F2 and F3. The other variants emit an empty tile field.

```text
BUILD/pipeline_cuda.exe --input frames --reference reference --sigma 1 --radius 3 --threshold 100 --hz 0 --tile 32x16 --warmup 20 --frames 100 --variant VARIANT --slots SLOTS --csv raw.csv --run-id ID
```

Start with a new raw.csv. The ID is the seven-character commit prefix, variant, slot count and one-based repeat, e.g. `eb3b864-F3-s2-r1`. The program appends 120 rows per process. The first 20 have warmup=1. The next 100 have warmup=0. No camera pacing or mask file output was enabled. The program compared all masks after timing.

## Metrics and artifacts

- **frames.csv.gz** holds the original pipeline_cuda CSV bytes, with a single header. Decompressed SHA-256 is `82cc88f28b1c244a90d4d8abb15da51b1eaff033bfeba387f2c04a148ec1254e`.
- **runs.csv** contains one row per process, in execution order, with UTC launch and exit timestamps. P95 mask latency is the 95th smallest of 100 measured latency_ms values. At hz=0, the host steady clock starts each frame after copying its input into the pinned host buffer, just before enqueueing work. The host records ready_ms when it observes download completion. Kernel-only CUDA event times are present separately in the raw CSV. Input decoding, reference checking and CSV output are outside the measured span.
- **FPS** is throughput over measured frames, computed as 1000 × 100 / (maximum ready_ms − minimum available_ms). This definition covers both slot counts, including overlap. All 60 per-run P95 and FPS values were cross-checked with tools/analyze.py from the cleanup revision.
- **summary.csv** gives the median, minimum and maximum of each metric across the five runs for each revision and configuration. Frame counts, differing pixels and drops are totals. diff_pixels sums measured pixel mismatches, warmup_diff_pixels sums warmup mismatches, and dropped includes every frame.
- **clocks.csv.gz** contains 202 device-wide nvidia-smi samples at a requested 250 ms interval across the 60 processes. Timestamps are local time (UTC+01:00). Samples cover startup, measured work, validation and exit. Graphics clocks ranged from 2,535 to 2,775 MHz, memory clocks from 10,381 to 10,631 MHz, and temperatures from 46.67 to 50.84 °C. Sampled states were P0 and P2. The two revision blocks ran consecutively with dynamic clocks on an active desktop, so timing differences can include clock and host variation.

The raw data passed checks for unique run membership, frame order, warmup boundaries, geometry, filter settings, tile/slot configuration, positive timing spans and GPU event durations, mask equality and zero dropped frames. All per-configuration P95 and FPS ranges overlapped between revisions.

## Baseline for future CUDA changes

For 1080p at maximum throughput, the cleanup revision (`4dd5b54`) achieved its lowest
median P95 mask latency with F3 and one slot (0.5517 ms, 1,340.2 FPS). F3 with two slots
had the highest throughput (2,238.3 FPS, 0.6882 ms P95). Compare future runs against
the corresponding variant and slot count in `summary.csv`, using the same inputs and
the per-run spread in `runs.csv`. All 7,200 masks, including warmup, matched the original
sequential reference.
