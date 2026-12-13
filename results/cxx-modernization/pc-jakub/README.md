# C++ modernization benchmarks on PC-Jakub

> **Result for this branch:** read the [whole-PR comparison](selected/whole-pr/README.md). The rest of this page documents the individual experiments that led to it. The `overwrite` experiment and the `combined` ref that contains it were **rejected** and are not part of PR #3, so their rows below, including the −30.5% two-slot throughput, do not describe the merged code. The F2 radius-three kernel added after these runs has not been benchmarked here.
>
> Local paths of the benchmark machine are replaced with `<scratch>` (the scratch root of a run) and `<home>` in all logs, commands and archives.

The [whole-PR comparison](selected/whole-pr/README.md) measures PR #3 directly against its C++17 merge base, including PR #2.

The [selected four-change revision](selected/README.md) has a separate comparison against the same base. It includes six fresh matched pairs per workload and a compiler check for both Sobel implementations.

Seven Release builds ran on the same RTX 4070 SUPER and Intel Core i5-13600K. Each comparison uses six adjacent, serial base/candidate pairs with the order reversed on even pairs. Integration used a clean checkout of the published combined ref, its own binaries and fresh runs of the same base. Its build, tests and benchmarks followed every individual experiment. All ten changed source and test files matched the individual patches, including the file modified by both overwrite and F3. [Integration check](integration-check.csv)

Synchronous mask construction incurred 61,470 process page faults on the base and 243.0 with overwrite. The median paired allocation change was -98.8%, while steady throughput changed by -20.8% in synchronous F3 and -30.3% with two slots. The median paired full-process wall changes were -0.2% and -1.5%.

Radius-three specialization changed median kernel event duration by -60.4% with one slot and -55.6% with two. The combined two-slot path recorded -53.8% in kernel event time and -30.5% in host-observed throughput. The two-slot product records readiness before copying the pinned output to retained host storage. That copy still consumes time before subsequent submissions, so faster kernels can coexist with slower completed-frame throughput.

The isolated mdspan sequential caller changed throughput by +22.3%. The integrated sequential change was +25.0%. For span, the end-to-end PGM dump wall changed by +0.3% [-2.9, +2.3], and steady padded-write P95 changed by -0.5% [-10.3, +1.5]. All exported PGM files matched byte for byte.

## Measured changes

Each cell gives the base median, candidate median and median of the six paired percentage changes. The two medians and the paired percentage are calculated independently. Lower times and higher throughput indicate improvements. The raw values, observed ranges on each side, ranges of paired changes, and counts in each direction are in [summary.csv](summary.csv). Individual deltas and the identity and order of both processes are in [pairs.csv](pairs.csv).

### Individual refs

| Candidate | Caller | Process wall, ms | Steady P95, ms | Throughput, frames/s | Kernel event, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| overwrite | CUDA synchronous F3 | 793.3 → 793.3 (-0.2%) | 0.766 → 0.975 (+27.2%) | 1,333.7 → 1,058.7 (-20.8%) | — |
| overwrite | CUDA F3, 2 slots | 763.8 → 752.2 (-1.5%) | 0.694 → 0.890 (+29.5%) | 2,260.7 → 1,581.5 (-30.3%) | 0.303 → 0.304 (+0.7%) |
| jthread | Live file to EOF | 1,042.5 → 1,041.2 (-0.1%) | — | — | — |
| jthread | Live file, early quit | 249.2 → 248.9 (-0.4%) | — | — | — |
| span | PGM dump CLI | 487.5 → 486.5 (+0.3%) | — | 246.2 → 246.7 (-0.3%) | — |
| span | PGM padded writer | 555.6 → 547.7 (-1.6%) | 2.256 → 2.258 (-0.5%) | 466.4 → 469.4 (+0.3%) | — |
| mdspan | Sequential CPU | 21,619 → 17,588 (-18.4%) | 205.6 → 172.5 (-13.6%) | 5.373 → 6.601 (+22.3%) | — |
| f3-r3 | CUDA synchronous F3 | 788.6 → 783.8 (-0.6%) | 0.775 → 0.610 (-21.3%) | 1,326.6 → 1,718.3 (+30.7%) | — |
| f3-r3 | CUDA F3, 1 slot | 805.1 → 779.2 (-3.9%) | 0.552 → 0.385 (-30.1%) | 1,333.8 → 1,709.8 (+27.6%) | 0.278 → 0.110 (-60.4%) |
| f3-r3 | CUDA F3, 2 slots | 767.5 → 765.5 (+0.6%) | 0.738 → 0.707 (-3.7%) | 2,149.5 → 2,237.8 (+3.6%) | 0.305 → 0.135 (-55.6%) |
| f3-r3 | CUDA F3, radius 2, 2 slots | 765.7 → 767.1 (+0.4%) | 0.752 → 0.730 (-4.5%) | 2,059.4 → 2,182.3 (+5.0%) | 0.299 → 0.299 (-0.0%) |

### Integrated ref (rejected: contains overwrite)

| Candidate | Caller | Process wall, ms | Steady P95, ms | Throughput, frames/s | Kernel event, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| combined | CUDA synchronous F3 | 819.8 → 800.6 (-3.7%) | 0.836 → 0.873 (+3.6%) | 1,261.1 → 1,198.3 (-5.1%) | — |
| combined | CUDA F3, 1 slot | 801.2 → 773.9 (-3.0%) | 0.568 → 0.394 (-30.7%) | 1,290.3 → 1,265.7 (-1.9%) | 0.279 → 0.114 (-58.8%) |
| combined | CUDA F3, 2 slots | 765.4 → 764.0 (-0.6%) | 0.729 → 0.931 (+27.1%) | 2,187.3 → 1,519.9 (-30.5%) | 0.305 → 0.141 (-53.8%) |
| combined | CUDA F3, radius 2, 2 slots | 771.2 → 764.5 (-1.0%) | 0.749 → 0.964 (+28.7%) | 2,079.1 → 1,488.1 (-29.3%) | 0.300 → 0.305 (+1.4%) |
| combined | Sequential CPU | 21,742 → 17,473 (-19.8%) | 203.1 → 165.4 (-17.7%) | 5.337 → 6.635 (+25.0%) | — |
| combined | PGM dump CLI | 482.3 → 486.2 (+0.5%) | — | 248.8 → 246.8 (-0.5%) | — |
| combined | PGM padded writer | 560.2 → 575.3 (+2.2%) | 2.326 → 2.494 (+5.1%) | 459.9 → 454.3 (-0.7%) | — |
| combined | Live file to EOF | 1,042.0 → 1,040.4 (-0.1%) | — | — | — |
| combined | Live file, early quit | 249.8 → 249.7 (-0.3%) | — | — | — |

### Allocation, first mask and page faults

These are separate instrumented diagnostic processes. Each cell shows the median of six runs per side. The diagnostic source generator copies the real CLI entry point into its build directory, inserts four samples, and links separate executables to the matching product objects. The primary comparison uses the clean product binaries. The overwrite ref also widens the asynchronous slot frame index to 64 bits. Both diagnostic binaries ran through all 120 frame comparisons on every launch.

| Candidate | Caller | Mask allocation, ms | Allocation faults | Timed loop faults | Creation to timing origin, ms | Creation to first ready, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| overwrite | CUDA synchronous F3 | 28.56 → 0.354 | 61,470 → 243.0 | 42,706 → 104,184 | 296.3 → 264.2 | 375.3 → 346.0 |
| overwrite | CUDA F3, 2 slots | 29.00 → 0.320 | 61,471 → 242.5 | 2,583.0 → 63,992 | 377.1 → 346.0 | 379.2 → 348.4 |
| combined | CUDA synchronous F3 | 28.68 → 0.341 | 61,471 → 243.0 | 42,474 → 103,544 | 295.7 → 261.1 | 376.5 → 342.5 |
| combined | CUDA F3, 2 slots | 28.96 → 0.330 | 61,471 → 243.0 | 2,395.5 → 64,256 | 368.1 → 342.8 | 370.3 → 345.0 |

Allocation elapsed time brackets the measured-mask constructor. Fault counts are Windows process-wide `PageFaultCount` deltas across construction and across the timed loop, including warmup. They include soft faults. The loop sample for the asynchronous CLI precedes slot teardown. The first-ready estimate adds the product's frame-zero ready offset to the wall-clock offset from Windows process creation to the sample immediately after its timing origin. Sampling that origin adds a small measurement offset. In the synchronous CLI the first frame initializes CUDA inside the timed loop. In the asynchronous CLI the timing origin follows CUDA slot creation, and ready precedes copying the downloaded mask into retained host storage. Comparing like callers preserves these boundaries.

The primary wall clock brackets launching and waiting for the process. It includes input enumeration and reads, setup, page touches, computation, validation, CSV I/O and teardown. The PGM cases include file output. Exported-mask audits ran separately. File-system caches and device clocks followed normal desktop behavior.

### Recorded-input shutdown

The harness generated a 320 × 180 MJPEG AVI from the first 24 synthetic input frames at 24 Hz. The official OpenCV SDK supplied its video backend. Every run opened the file on its own private Win32 desktop. At EOF, shown frames plus reported replacements had to equal 24. For early exit the harness waited for the child PID's HighGUI window, waited 140 ms and posted a q character only to that window. It required partial playback, a zero exit within eight seconds and the executable's post-join summary. Both revisions explicitly join the worker before printing that summary. The jthread revision also requests stop after the display loop, rechecks the token after a paced sleep and relies on jthread destruction during unwinding. The runtime tests exercise EOF and early quit. A separate [final integrated EOF pass](final-live-smoke.csv) closed the session. Playback follows the recorded file rate.

| Candidate | Base / candidate shown at EOF | Base / candidate shown at quit | Median q to exit, ms | Paired q-to-exit change [range] |
| --- | --- | --- | ---: | ---: |
| jthread | 24 / 24 | 5 / 5 | 66.65 → 65.88 | -0.3% [-4.2, +8.6] |
| combined | 24 / 24 | 5 / 5 | 66.63 → 65.57 | -1.5% [-2.9, +2.9] |

## GPU resource evidence

Nsight Compute 2025.2.1 attached to both unmodified `pipeline_cuda` executables on device 0. Each request selected the first matching fused kernel and the LaunchStats, Occupancy, MemoryWorkloadAnalysis and WarpStateStats sections. Each returned exit code 1 and `ERR_NVGPUCTRPERM` under the logged-in account. Driver permissions stayed at their existing settings. Achieved occupancy, memory transactions and warp stalls are unavailable. The [base log](nsight-base.txt), [specialized log](nsight-f3-r3.txt) and [invocation](harness/profile.ps1) preserve the attempts. Both Nsight attempts finished before the timed CUDA comparisons.

The 32 × 16 output tile launches 34 × 18 threads. For sm_89, ptxas reported 39 registers/thread, 6,948 static shared bytes/block and 128 stack bytes/thread for the base kernel. Radius-three specialization used 36 registers, 3,204 shared bytes and zero stack bytes. The candidate's runtime-radius fallback retained 39 registers, 6,948 shared bytes and 128 stack bytes. All three reported zero spill loads and stores. In a separate untimed query, the CUDA driver loaded the fatbinary embedded in each measured executable. It confirmed the register and shared-memory counts, and predicted two 612-thread blocks per SM for all three kernels. That is 40 resident warps out of 48, or 83.3% theoretical occupancy, in both revisions. The standalone F3 and combined executables carry the same GPU fatbinary SHA-256. [Driver occupancy results](cuda-occupancy.csv) · [Query code](harness/occupancy.py)

Runtime GPU timing in the tables uses CUDA events bracketing the kernels. [Compiler resources](cuda-resources.csv)

## Validation and build

| Build | Source commit | CTest passed |
| --- | --- | ---: |
| base | `854fec4c8ad5eed878f4afaa41ee11efd4a31d20` | 146 |
| overwrite | `ca2ba0d7986ecfb80d2df625f72946badcbf5cfe` | 146 |
| jthread | `78aac9deca70102255c4cd0d91487c8f03683ea6` | 146 |
| span | `5484243d0553229d83abce35cb2ac679f7acc476` | 146 |
| mdspan | `a682dbe17ff8f5a73f9b0b5e263725435e8eb03f` | 147 |
| f3-r3 | `4725a7765d92cf97656aa5f06716956bc3cb542f` | 146 |
| combined | `1aee405b6ce4602216e50497d846b6b2406a629b` | 147 |

All seven suites reported zero failures, skips or disabled tests. Across 288 paired benchmark processes and 24 separate exported-mask audits, all 25,920 measured, warmup and audit frame rows reported zero differing pixels and zero drops. The harness also verified 8,640 full PGM file hashes across input re-exports and mask audits. Live replacements are recorded separately.

The host used Windows x64 26300.9974, WDDM driver 621.35, 12,282 MiB GPU memory and the existing 233.20 W power limit. MSVC 19.44.35230.0, CMake 3.31.6-msvc6, Ninja 1.12.1, CUDA 12.9.86, local GoogleTest 1.18.0 and the official OpenCV 4.12.0 x64 vc16 SDK were shared across builds. C++ used the MSVC C++23-capable dialect, CUDA used C++20, and Release code was built for compute_89 and sm_89. CUDA, live support and tests were enabled. Optional OpenMP, MPI and FFmpeg pipeline input were disabled. Every build included pipeline, pipeline_cuda, pipeline_live, pipeline_tests and test_cuda. The compiler logged resource consumption with `-Xptxas=-v`. [Build commands](harness/build.cmd) · [Build and test logs](build-test-logs.txt.gz) · [Test cases](ctest.csv) · [Executable hashes](binaries.csv)

### Inputs and measurement boundaries

- The fixture contains 120 deterministic 1920 × 1080 lossless PGMs. The reused radius-three masks were produced by the original sequential reference at `eb3b8640b84aa14712607e1d76a9847335fe4ec7`. The same original executable generated a separate 120-mask radius-two oracle. File digests cover the concatenation of complete PGMs in filename order, including headers. The harness checks frame IDs, parameters, warmup flags and one output record per input. Full export audits cover every original index with warmup zero. [Fixture hashes](fixtures.csv) · [Per-frame hashes](frame-sha256.csv) · [Generator](harness/generate.py)
- Primary CUDA and CPU measurements use sigma 1, threshold 100, unpaced input, 20 warmup and 100 measured frames. Steady P95 selects the 95th ordered per-frame latency. Throughput divides 100 frames by the interval from first measured availability to last measured readiness. Product metrics were cross-checked with the repository's `tools/analyze.py`. The per-process GPU event metric is the median over those same 100 frames. Synchronous host timing includes copies and synchronization.
- The `--dump-frames` PGM measurement times the real CLI reading and writing all 120 files into a new directory. FPS uses complete process wall time. The separate padded writer invokes the matching build's real `write_pgm` on each synthetic image with 17 trailing sentinel bytes per row. P95 times individual write calls, including flush and close. Its throughput uses the steady 100-frame output interval. Each output must match the corresponding packed input file exactly. CTest also checks a 7 × 5 view with stride 10. The mdspan suite adds a padded rectangular Sobel-gradient test.
- The process order was base first for pairs 1, 3 and 5, and candidate first for 2, 4 and 6. Each paired comparison launched two fresh processes. Ranges describe these six observations on this desktop. All full CTest passes ran outside the benchmark batches. The desktop retained its normal background activity.

### Reproduction and raw evidence

Run the harness from a scratch root containing a checkout `src-<build>` at each listed SHA, the staged CUDA and GoogleTest directories, fixture and references. The recorded commands and logs use `<scratch>` for that root. The OpenCV SDK SHA-256 was `b753b14d880b9bc8d89d6acd3b665c040baec0211078435432fcae117db707af`. The NVIDIA redistributable archive SHA-256 was `e9d558654c98d83049969d133b98922b53ab8f4e3ba9e0a37bdb5e2ff300b7de`. Both downloads were verified before extraction. [OpenCV release](https://github.com/opencv/opencv/releases/tag/4.12.0) · [NVIDIA redistributable](https://developer.download.nvidia.com/compute/cuda/redist/nsight_compute/windows-x86_64/nsight_compute-windows-x86_64-2025.2.1.3-archive.zip)

- [Process metrics and UTC timestamps](runs.csv) and [exact commands](commands.csv) identify every timed, diagnostic, lifecycle and audit process. [Stdout](process-stdout.txt.gz) includes the phase diagnostics and post-join summaries.
- [Product frames](product-frames.csv.gz), [diagnostic frames](phase-frames.csv.gz) and [audit frames](audit-frames.csv.gz) preserve the CLI's CSV fields with one header and normalized newlines. [Writer frames](writer-frames.csv.gz) record timestamp pairs for all padded PGM calls.
- [GPU telemetry](gpu-telemetry.csv.gz) records the 500 ms device-wide samples for the named benchmark sessions, in local time (UTC+01:00). They include setup, validation and gaps. The short lifecycle launches did not collect GPU telemetry.
- [Benchmark runner](harness/bench.py), [private desktop lifecycle harness](harness/live.py), [phase probe generator](harness/diag.py) and [padded caller](harness/padded.cpp) contain the measurement and validation logic. The launch sequence is recorded in [replay commands](replay.txt).
