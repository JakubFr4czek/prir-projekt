# PR #3 from the C++17 merge base to the final revision

PC-Jakub measured `e6668ef7e7acb410b36080c70aa2dd3beb5d8208` (main after PR #2) against `de39a16fea3f1c7cf31ecbf9bbb2076797f679b1` (final PR #3). The latter has the same production and test sources as `bd3cf43`. Each value below comes from fresh processes built from those two endpoints.

Median paired throughput rose 24.3% on the sequential CPU, 30.6% on synchronous F3 and 31.6% on one-slot F3. All three gained FPS in every pair. With two slots at radius 3, the median paired change was −56.4% in kernel time, +0.5% in throughput (four gains, two losses) and −0.1% in process wall (three shorter, three longer). The two-slot radius-2 control also changed +0.5% in throughput.

## Absolute performance

Each cell gives the baseline → final median across six processes. Frame P95 is the 95th ordered latency in each process's 100 measured frames. FPS uses the span from first measured availability to last measured readiness. Wall time covers process launch through exit, including input, GPU initialization where applicable, warmup, validation, and shutdown. Kernel time is the median measured-frame CUDA event interval. Only the slot-based executable reports it.

| Workload | FPS | Frame P95 (ms) | Process wall (s) | Kernel (ms) |
| --- | ---: | ---: | ---: | ---: |
| Sequential CPU | 5.36 → 6.62 | 207.93 → 181.51 | 21.655 → 17.480 | — |
| Sync F3, r3 | 1,351.5 → 1,774.7 | 0.766 → 0.579 | 0.762 → 0.749 | — |
| One slot, F3, r3 | 1,350.0 → 1,796.9 | 0.546 → 0.369 | 0.768 → 0.742 | 0.275 → 0.103 |
| Two slots, F3, r3 | 2,293.9 → 2,296.0 | 0.683 → 0.688 | 0.733 → 0.732 | 0.298 → 0.130 |
| Two slots, F3, r2 | 2,277.8 → 2,292.0 | 0.695 → 0.685 | 0.738 → 0.734 | 0.2944 → 0.2936 |

## Paired changes

Each cell gives the median percentage change [minimum, maximum] and the number of positive/negative changes across six pairs. Each percentage is calculated within its own pair as `100 × (final / baseline − 1)`. Higher FPS and lower times are favorable. The ranges describe the observed pairs.

| Workload | FPS change (%) | P95 change (%) | Wall change (%) | Kernel change (%) |
| --- | ---: | ---: | ---: | ---: |
| Sequential CPU | +24.3 [+17.3, +29.7] 6/0 | -12.8 [-25.0, -1.6] 0/6 | -19.6 [-22.6, -15.4] 0/6 | — |
| Sync F3, r3 | +30.6 [+26.7, +33.1] 6/0 | -24.6 [-30.8, -20.4] 0/6 | -1.5 [-6.3, -0.1] 0/6 | — |
| One slot, F3, r3 | +31.6 [+30.3, +34.6] 6/0 | -32.4 [-34.4, -30.5] 0/6 | -3.3 [-7.1, +0.5] 1/5 | -62.3 [-62.7, -61.4] 0/6 |
| Two slots, F3, r3 | +0.5 [-0.9, +2.9] 4/2 | +0.5 [-4.8, +2.7] 3/3 | -0.1 [-3.7, +2.1] 3/3 | -56.4 [-56.8, -56.1] 0/6 |
| Two slots, F3, r2 | +0.5 [-0.3, +2.5] 5/1 | -1.3 [-3.9, +1.9] 2/4 | -0.9 [-3.7, +2.9] 2/4 | -0.4 [-1.1, +1.7×10⁻⁷] 1/5 |

## Build and validation

Windows 11 build 26300.9974, Core i5-13600K, RTX 4070 SUPER, driver 621.35. Both Ninja Release builds used MSVC 19.44.35230.0, CUDA 12.9.86, sm_89, OpenCV 4.12.0 and GoogleTest 1.18.0. The project selected its native language standards. The compilation databases contain these flags for all project translation units, including the synchronous CUDA caller.

| Revision | CMake CXX / CUDA standard | MSVC (17 compile entries) | NVCC (4 compile entries) | Full CTest |
| --- | --- | --- | --- | ---: |
| Baseline | 17 / 17 | `-std:c++17` | `-std=c++17` | 146/146 |
| Final | 23 / 20 | `-std:c++latest` | `-std=c++20` | 147/147 |

The replay used the original 120 deterministic 1920 × 1080 PGM frames and both original mask oracles. All 360 source files matched their archived SHA-256 digests. Each timed process ran 20 warmup and 100 measured frames, sigma 1, threshold 100 and unlocked input rate. Slotted CUDA used a 32 × 16 tile. Pairs ran serially, baseline first in pairs 1, 3 and 5, final first in 2, 4 and 6. GPU clock management stayed under the driver.

All 7,200 timed frame rows, including warmup, recorded zero differing pixels and zero drops. After timing, ten separate export processes wrote all 120 masks for each workload and revision. All 1,200 exported files matched the corresponding radius-specific oracle byte for byte by SHA-256. [Export hashes](mask-sha256.csv.gz) · [Original independent manifest](../../frame-sha256.csv)

## Evidence and replay

[30 paired observations with process order and UTC timestamps](pairs.csv) · [Unrounded medians, ranges and sign counts](summary.csv) · [8,400 timed and export frame rows](frames.csv.gz) · [Run commands, executable hashes, compile commands, CTest XML, build logs and GPU telemetry](validation.zip)

From a fresh sibling of the original PC-Jakub scratch directories, with this reporting branch checked out as `report`, run the following commands in order. The [fixture replay notes](../../replay.txt) identify the original SDK and oracle locations.

```powershell
$selected = 'report/results/cxx-modernization/pc-jakub/selected'
git -C report worktree add --detach ../src-base e6668ef7e7acb410b36080c70aa2dd3beb5d8208
git -C report worktree add --detach ../src-final de39a16fea3f1c7cf31ecbf9bbb2076797f679b1
Copy-Item "$selected/build.cmd" .
Copy-Item ../2026-11-24-act-as-the-test-sub-db0c13b1/radius2 . -Recurse
New-Item -ItemType Directory evidence
.\build.cmd base
.\build.cmd final
python "$selected/whole-pr/measure.py"
```
