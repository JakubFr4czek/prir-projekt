# Paired CUDA experiments on PC-Jakub

All builds, tests and benchmark processes ran sequentially on 2026-11-24. Each candidate was one independent commit on the base. The runner fetched the named branches from the private origin and used the base checkout and separate candidate source archives. Every measured executable came from its own clean build directory.

| Origin branch | Measured commit | Passed CTest | CUDA subset passed |
| --- | --- | ---: | ---: |
| perf/cuda-pipeline | `088dd4a5e8cd2f565d9119bfacebde663ef30784` | 145 | 110 |
| perf/f3-interior | `fed6310b6dd084e323b57dc1f11b96cf96063ee1` | 145 | 110 |
| perf/cuda-download | `e04bb1c21a76412f72325156018199a776579467` | 145 | 110 |
| perf/cuda-packed-frames | `9b03c8064cb7eedca4803edf0425e10440339329` | 146 | 111 |

The packed-frame suite includes `CudaStrides.HandlesIndependentInputAndOutputPadding`. CTest reported zero failures and zero skips across all four builds. Test names and elapsed times are in `ctest.csv`. SHA-256 digests for both CLIs and the CUDA test executable are in `binaries.csv`.

## Machine and build commands

PC-Jakub ran Windows x64 26300.9974 on an Intel Core i5-13600K with one NVIDIA GeForce RTX 4070 SUPER (12,282 MiB, WDDM, active display, driver 621.35, reported power limit 233.20 W). Clock and power settings came from the existing desktop configuration.

Visual Studio 2022 Build Tools supplied MSVC 19.44.35230.0, CMake 3.31.6-msvc6 and Ninja 1.12.1. The staged toolkit supplied NVCC 12.9.86 and the local GoogleTest source was 1.18.0. Start an x64 developer prompt with `vcvars64.bat`. Set `CUDA_PATH` to the staged toolkit and prepend its bin directory, CMake and Ninja to PATH. For each source and build directory run

```text
cmake -S SOURCE -B BUILD -G Ninja -DCMAKE_BUILD_TYPE=Release -DPIPELINE_WITH_CUDA=ON -DPIPELINE_CUDA_ARCH=89 -DCMAKE_CUDA_ARCHITECTURES=89 -DPIPELINE_WITH_OPENMP=OFF -DPIPELINE_WITH_MPI=OFF -DPIPELINE_WITH_VIDEO=OFF -DPIPELINE_WITH_LIVE=OFF -DBUILD_TESTING=ON -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=GTEST
cmake --build BUILD --target pipeline pipeline_cuda pipeline_tests test_cuda
ctest --test-dir BUILD -j1 --output-on-failure --output-junit ../ctest-REV.xml
```

Release builds targeted compute_89 and sm_89 with C++17, host /EHsc /O2 /Ob2 /MD and NDEBUG. The local directory names in `commands.csv` distinguish the builds. `b-repo` is the base build.

## Inputs and accuracy

Each process predecoded the same 120 deterministic 1920×1080 grayscale PGM frames in filename order. Reference masks came from the original sequential executable at `eb3b8640b84aa14712607e1d76a9847335fe4ec7`. Before and after the benchmarks, the runner hashed the concatenation of complete PGM files in each directory, including headers. Both digests matched the [style baseline manifest](https://github.com/JakubFr4czek/prir-projekt-private/blob/8a3b426/results/style-baseline/pc-jakub/manifest.md), which records the generation recipe.

| Directory | Files | SHA-256 |
| --- | ---: | --- |
| Input frames | 120 | `ae7120a1e3ec129bd3ceefc4754b8b64979b1289572ac5c1c3d5602b414d7b73` |
| Original sequential masks | 120 | `4785c29ab312e66c7cab67b183c76763482df2be8b01ea6bff120b65e9fb18a4` |

The harness verified 120 consecutive, unique frame IDs per timed process, with warmup set on IDs 0–19 and clear on IDs 20–119. The executables compared every pixel with the supplied original masks after timing. All 7,200 CSV rows had zero `diff_pixels` and zero `dropped`, including all 1,200 warmup rows. The CSV writer emits a literal zero for dropped frames. Checking frame IDs, row counts and mask identity also verified frame delivery.

The harness separately checked SHA-256 of each of the 6,000 exported measured PGMs against its individual reference. With 20 warmups, the CLIs export only IDs 20–119, renumbered from zero. To independently check IDs 0–19 as files too, ten additional verification processes replayed both sides of all five comparisons with `--warmup 0 --frames 120`. All 1,200 replay exports matched their respective reference PGMs byte for byte by SHA-256. The timing summaries use only the original 60 timed processes.

## Pairing and measurements

Six adjacent base/candidate pairs per comparison gave three base-first and three candidate-first pairs. The first round visited A1, A2, B-immediate, B-default, C. Later rounds rotated the starting comparison. Every pair had its own fresh base process. All timed commands used sigma 1, radius 3, threshold 100, hz 0, 20 warmup frames and 100 measured frames. The following commands show the differing options. `commands.csv` records all 70 full invocations. Both programs wrote masks and CSV after the timed frames.

| Comparison | Base | Candidate |
| --- | --- | --- |
| A1 | pipeline_cuda F3, tile 32x16, one slot | Same options, interior-tile kernel |
| A2 | pipeline_cuda F3, tile 32x16, two slots | Same options, interior-tile kernel |
| B-immediate | pipeline_cuda F3, tile 32x16, two slots, default deferred | Same options plus --d2h-schedule immediate |
| B-default | Same base default | Same options with the candidate schedule flag omitted (default deferred) |
| C | pipeline --engine cuda --variant F3 --csv, synchronous engine | Same options, packed-frame copies |

P95 is the 95th ordered host mask latency among 100 measured frames. FPS is 100,000 divided by the span in milliseconds from the earliest measured availability to the latest measured ready time. These metrics were cross-checked against `tools/analyze.py` on every timed run. For pipeline_cuda, availability follows the host copy into the input slot and ready is the host observation of download completion. GPU event durations cover the kernels. `median_gpu_ms` and `mean_gpu_ms` aggregate the 100 measured per-frame event durations within each process. The synchronous engine times the full per-frame engine call on the host and emits an empty GPU event field.

## Paired changes

Values are median candidate change across six pairs, with observed minimum and maximum pair changes in brackets. Each pair uses 100 × (candidate / base − 1). Lower latency and GPU time, and higher FPS, indicate improvement.

| Comparison | P95 latency | FPS | Median kernel event time |
| --- | ---: | ---: | ---: |
| A1 | +0.42% [-1.22, +8.02] | -1.22% [-3.14, +0.42] | +0.11% [-0.98, +0.73] |
| A2 | -2.16% [-14.95, +13.64] | +1.51% [-6.84, +11.49] | +0.18% [-0.35, +1.20] |
| B-immediate | +12.36% [+4.40, +25.24] | -11.52% [-18.42, -6.48] | -9.46% [-10.59, -8.89] |
| B-default | +4.18% [-10.54, +7.25] | -5.27% [-8.19, +11.13] | -0.36% [-1.31, +0.56] |
| C | -12.32% [-23.68, -8.27] | +13.36% [+10.98, +24.56] | — |

The desktop used dynamic clocks. Across the timed benchmark session, 357 device-wide samples at a requested 250 ms interval recorded graphics clocks of 2,535 MHz in every sample, memory clocks of 10381–10631 MHz and temperatures of 45.85–48.07 °C. Clock samples span process startup, timed frames, mask checking, file export and intervals between processes. The 250 ms sampling interval exceeds the measured frame window of individual runs. The observed ranges describe this session on this GPU.

## Files

- `frames.csv.gz` and `audit-frames.csv.gz` preserve the respective raw frame CSV bytes with a single header, in launch order.
- `runs.csv` records UTC process times, configuration, pair, side, warmup and measured checks, and per-process metrics. `audits.csv` records the separate full-output verification launches.
- `pairs.csv` gives both process IDs, absolute metrics and relative changes for all 30 pairs. `summary.csv` gives each side's medians and observed ranges. `paired-summary.csv` gives the median and range of paired percentage changes and the number of improving pairs.
- `clocks.csv.gz` holds local-time samples (UTC+01:00) from `nvidia-smi --query-gpu=timestamp,pstate,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader,nounits -lms 250`. `run-clocks.csv` summarizes samples between each process's UTC launch and exit.
- `commands.csv`, `ctest.csv` and `binaries.csv` record exact benchmark commands, individual test outcomes and executable identities.

## Implementation decision

Adopt the bulk host copies for contiguous input and output in the synchronous CUDA engine.
Keep the row-by-row path independently for each padded view. On the RTX 4070 SUPER at 1080p,
all six pairs improved on both metrics (median paired P95 −12.32%, throughput +13.36%).

Two alternatives have already been evaluated under the conditions above:

- **F3 interior tile indexing** (`fed6310`). At one and two slots the median paired GPU time changed by less than 0.2%. With two slots, throughput improved in three of six pairs.
- **Immediate mask downloads** (`e04bb1c`). With F3 and two slots, P95 worsened and throughput fell in every pair (median paired changes +12.36% and −11.52%).

Consult [the paired measurements](pairs.csv) and [their summary](paired-summary.csv) before revisiting either alternative on a different workload or GPU.
