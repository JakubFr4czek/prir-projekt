# Padded PGM writer release check on PC-Jakub

**Keep the row span.** The archived MSVC Release binaries used for the six-pair result at `ff99a85` execute the same instructions. Reverting the span would give this caller the same row loop and the same stream calls.

## What shipped in the two executables

The base is `854fec4` and the selected build is `bd3cf43`. Both original `padded.exe` hashes matched the [selected manifest](binaries.csv). In the corresponding `pgm.cpp.obj` files, the entire 652-byte `write_pgm` function matches byte for byte. All 31 COFF relocations match by instruction operand offset, relocation type and target symbol name. The six exception-cleanup routines match as well. Both builds used MSVC 19.44.35230 with `/O2 /Ob2 /DNDEBUG /MD -std:c++latest`. [Disassembly with resolved relocation names and object hashes](padded-codegen.txt)

The seven instructions at offsets `0x1a0–0x1b9` pass the active width, row pointer and stream to one imported `std::ostream::write`, advance the pointer by the stride, decrement the row count and branch back. The stream flush follows the loop. For this fixture both binaries issue 1,080 writes of 1,920 bytes per frame and advance 1,937 bytes between rows.

The linked executables also have identical 44,191-byte virtual `.text` sections at RVA `0x1000` (SHA-256 `2117178cd843a240b2eef369e9343bf08b74f1bb7a32089dfec298407d840a4e`). Both use preferred image base `0x140000000`. Comparing the complete 80,384-byte files found differences only in the PE file-header and debug-directory timestamps, at file offsets `0xf8` and `0xe4e4`. Zeroing those two four-byte fields gives identical files.

## Same-path repeat

| Comparison | Pairs | Median paired P95 change | Median paired throughput change |
| --- | ---: | ---: | ---: |
| Original base/selected | 6 | +64.8% | −22.1% |
| Same-path base/selected | 24 | −6.6% | +22.4% |
| Same-path base/base | 12 | −5.8% | +2.9% |

In the repeat, the selected process had lower P95 in 20/24 pairs and higher throughput in 19/24. The per-process medians were 2.665 ms and 362.9 frames/s for base, and 2.448 ms and 440.8 frames/s for selected. The earlier [isolated span comparison](../README.md) measured −0.5% paired P95 and +0.3% throughput.

Two of the 12 **same-binary** pairs exceeded both original median regressions at once. In block 4, pair 5, the same executable measured 2.665 ms versus 26.744 ms P95 (+903.5%) and 429.2 versus 181.6 frames/s (−57.7%). Observed P95 changes across the controls ranged from −93.5% to +903.5%. The repeat reverses the original medians, and the control shows that run-to-run variation on this I/O workload is sufficient to produce the reported slowdown. The matching machine code rules out a span instruction cost on this build. The specific cause of individual stalls remains unknown.

All **8,640/8,640** exported files matched the archived input SHA-256 values, including headers and every active pixel. Across all launches, the highest pre-launch CPU sample was 10.5% and the highest disk sample was 4.42 MiB/s.

## Measurement and replay

Six randomized blocks each contained four base/selected pairs (two per order) and two base/base pairs (one per label order). The 72 fresh processes ran serially. Before each one, the runner copied the appropriate archived executable to the same scratch `padded.exe`, verified its hash, then waited for a one-second host sample at or below 15% total CPU and 16 MiB/s total physical-disk traffic. Every launch had the same working directory, arguments, input files, initially absent output directory and output filenames. The runner verified and removed each output after process exit. Windows used its normal filesystem cache. The gate measured pre-launch load only.

The original caller preloads 120 frames with 17 padding bytes per row. P95 is the 95th ordered duration among the final 100 write calls, including flush and close. Throughput is 100 frames divided by the interval from the first measured call's start to the last call's return. Each CSV delta is `100 × (R / L − 1)`. L always means base. R means selected for AB and the same base executable for AA. The order column records which label ran first. [Paired measurements and pre-launch load](padded-pairs.csv) · [Runner](padded-repeat.py)

To replay from a sibling scratch directory on PC-Jakub, pass the archived build root, original frames and a new empty run directory. Python 3.14.3 and seed 20261124 were used.

```powershell
python report/results/cxx-modernization/pc-jakub/selected/padded-repeat.py ../2026-11-24-act-as-the-test-sub-969f4c7d ../2026-11-24-act-as-the-test-sub-43c14ef8/frames run
```
