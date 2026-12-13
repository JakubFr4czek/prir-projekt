# Selected four-change revision on PC-Jakub

For the change from the original C++17 main through the final PR #3 revision, see the [direct whole-PR measurements](whole-pr/README.md).

The comparison uses the C++23 base `854fec4c8ad5eed878f4afaa41ee11efd4a31d20` and selected production revision `bd3cf433c9e3a81ecf88dbe84a9a99361085868a`. The selected build includes radius-three CUDA F3 specialization, strided mdspan for sequential Sobel with an ImageView fallback, row spans for PGM output, and jthread capture shutdown. Both builds retain the base measured-mask allocation.

Sequential CPU throughput rose **22.5%**, synchronous F3 rose **27.6%**, and one-slot F3 rose **28.1%**. Each improved in all six pairs. Radius-three kernel event time fell **60.6%** with one slot and **55.3%** with two. Two-slot end-to-end throughput varied across pairs, with a median change of **−1.2%**. The generic radius-two control had a median throughput change of **+0.9%** and a kernel time change of **−0.4%**.

The padded PGM writer had **22.1% lower steady throughput** and **64.8% higher P95 write latency**. P95 increased in all six pairs, with changes from +0.6% to +931.7%. Three selected processes took 816–1,425 ms, while the other three took 555–564 ms. The measurements include filesystem writes, flush and close. The cause of the long writes was not isolated. The packed PGM CLI's median wall change was −1.4%, with changes in both directions.

The [padded writer follow-up](padded-follow-up.md) compares the archived machine code and repeats this workload with a shared path, randomized side order and a same-binary control. Both builds emit identical writer instructions and calls. The release recommendation is to keep the row span.

All EOF runs displayed 24 frames. All early-quit runs displayed five. Both paths recorded zero drops. Median time from posting `q` to exit was 70.0 ms on base and 66.8 ms on selected, a paired change of −3.8% [−5.5%, −1.6%]. This lifecycle result covers recorded input on the Windows OpenCV backend.

## Correctness

| Check | Base | Selected |
| --- | ---: | ---: |
| Full native CTest, passed | 146/146 | 147/147 |
| Timed product CSV rows checked, including warmup | 3,600 | 3,600 |
| Full mask exports matching the original oracle by file SHA-256 | 600/600 | 600/600 |
| PGM CLI and padded-writer exports matching the original inputs by file SHA-256 | 1,440/1,440 | 1,440/1,440 |
| Live EOF and early-quit launches that exited cleanly | 12/12 | 12/12 |

Each product process checked frame identity, order, parameters, warmup flags, zero pixel differences and zero dropped frames. The additional 10 export audits used zero warmup and verified all 120 masks for each of the five callers on each build, including the generic radius-two path. The [per-export hashes](mask-sha256.csv.gz) match the [original per-frame manifest](../frame-sha256.csv). The inputs, both mask oracles, original sequential executable and recorded AVI also matched the [previous fixture digests](../fixtures.csv).

MSVC exposed `__cpp_lib_mdspan=202207L` in the selected C++23 dialect. Preprocessing the selected Sobel source confirmed the strided mdspan implementation. A separate scratch build forced inclusion of the real `<version>`, undefined the feature macro and put a failing `<mdspan>` header first on the project include path. The same source selected the ImageView implementation and linked with all eight host test objects. All 36 host tests passed, including padded rectangular Sobel. This simulates the missing feature on MSVC 19.44. Compatibility with other standard library releases requires testing those releases. [Compiler fixture](probe.py) · [Build, native and fallback test logs](validation.txt.gz)

## Measurement

PC-Jakub used a Core i5-13600K, RTX 4070 SUPER, Windows 11 build 26300.9974 and WDDM driver 621.35. Both clean Ninja Release builds used MSVC 19.44.35230.0, CUDA 12.9.86, sm_89, OpenCV 4.12.0 and GoogleTest 1.18.0. Builds, full test suites and benchmark processes ran serially. Each workload had six adjacent base/selected pairs, with selected first in pairs 2, 4 and 6. Each side launched a fresh process. The primary five callers used the original 1920 × 1080 fixture, sigma 1, threshold 100, 20 warmup frames and 100 measured frames. Radius was 3 except for the two-slot generic radius-2 control.

Steady throughput uses the interval from first measured availability to last measured readiness. P95 is the 95th ordered latency among the 100 measured frames. The GPU event metric is the median measured-frame kernel time per process. Process wall includes launch, input, setup, processing, validation and shutdown. PGM dump throughput uses all 120 files and process wall. The padded writer uses the original 17-byte row padding and a 100-frame steady write interval. Live playback uses the original 24-frame MJPG file and a private Windows desktop. EOF checks account for every decoded frame. Early quit posts the real window's `q` character and checks for a successful join before EOF.

## Paired results

Each cell shows the median paired percentage change [minimum, maximum]. Negative time changes and positive throughput changes are improvements. The ranges cover the six observed pairs on this desktop. Device clocks and filesystem caches followed their normal behavior.

| Caller | Process wall, % | Steady P95, % | Throughput, % | Kernel event time, % |
| --- | ---: | ---: | ---: | ---: |
| Sequential CPU | -18.8 [-24.7, -18.1] | -13.7 [-15.8, -12.3] | +22.5 [+21.8, +34.6] | — |
| Synchronous F3 | -3.7 [-8.0, -1.3] | -20.5 [-25.1, -9.7] | +27.6 [+23.7, +32.5] | — |
| F3, one slot | -1.8 [-4.8, +1.8] | -30.3 [-32.3, -28.2] | +28.1 [+25.3, +30.7] | -60.6 [-61.6, -58.8] |
| F3, two slots | +0.8 [-2.5, +3.3] | -0.1 [-2.6, +9.2] | -1.2 [-6.6, +4.0] | -55.3 [-55.7, -54.5] |
| Radius 2, two slots | +0.0 [-0.9, +4.8] | -2.8 [-8.5, +7.3] | +0.9 [-5.6, +5.0] | -0.4 [-0.7, +0.2] |
| PGM dump | -1.4 [-23.7, +35.7] | — | +1.4 [-26.3, +31.1] | — |
| Padded PGM writer | +21.1 [-1.1, +160.6] | +64.8 [+0.6, +931.7] | -22.1 [-78.8, +0.2] | — |
| Live EOF | -0.3 [-0.9, +0.0] | — | — | — |
| Live early quit | -1.5 [-2.6, -0.0] | — | — | — |

Absolute values are given below as the medians of six processes on each side.

| Caller | Base → selected, frames/s | Base → selected, kernel ms |
| --- | ---: | ---: |
| Sequential CPU | 5.42 → 6.63 | — |
| Synchronous F3 | 1,318.0 → 1,688.8 | — |
| F3, one slot | 1,337.9 → 1,723.8 | 0.278 → 0.110 |
| F3, two slots | 2,193.2 → 2,176.1 | 0.304 → 0.136 |
| Radius 2, two slots | 2,214.8 → 2,261.2 | 0.298 → 0.297 |

## Reproduction and evidence

Use a fresh sibling scratch directory on PC-Jakub. The original [replay instructions](../replay.txt) identify the staged SDKs, fixture and oracle generator. The commands below assume the reporting branch is checked out as `report` and the original scratch directories are still present. Run each step to completion in order. The compiler probe requires an x64 VS 2022 developer shell.

```powershell
$reportDir = 'report/results/cxx-modernization/pc-jakub'
$selected = "$reportDir/selected"
$prior = '../2026-11-24-act-as-the-test-sub-db0c13b1'
git -C report worktree add --detach ../src-base 854fec4c8ad5eed878f4afaa41ee11efd4a31d20
git -C report worktree add --detach ../src-selected bd3cf433c9e3a81ecf88dbe84a9a99361085868a
Copy-Item "$prior/fixture.avi" .
Copy-Item "$prior/radius2" . -Recurse
Copy-Item "$selected/build.cmd" .
Copy-Item "$reportDir/harness/padded.*" .
New-Item -ItemType Directory evidence
.\build.cmd base
.\padded.cmd base
.\build.cmd selected
.\padded.cmd selected
python "$selected/run.py" verify > inputs.log
python "$selected/probe.py" > probe.log
python "$selected/run.py" live
python "$selected/run.py" measure
python "$selected/run.py" audit
```

The [runner](run.py) calls the [original benchmark harness](../harness/bench.py) for each process. The [packager](pack.py) cross-checks the metrics with the repository analyzer and validates the complete matrix, hashes, pair order and absence of overlapping runs. To regenerate the archive, capture the host and GPU configuration in `host.log`, then run `python "$selected/pack.py"`. Python 3.14.3 and NumPy 2.4.4 were used.

- [Runs, commands and UTC timestamps](runs.csv) · [Individual pair deltas](pairs.csv) · [Medians, ranges and direction counts](summary.csv)
- [All product and audit frames](frames.csv.gz) · [Padded writer frames](writer.csv.gz) · [Process output and live summaries](stdout.txt.gz) · [Device-wide telemetry at 500 ms](gpu-telemetry.csv.gz)
- [Native test cases](tests.csv) · [Executable hashes](binaries.csv) · [Build flags, compiler-feature checks and complete test output](validation.txt.gz)
