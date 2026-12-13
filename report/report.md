# Final report: edge masks for AR overlays on the CPU, MPI and GPU

This report covers project R01, an image pipeline for AR overlays: a Gaussian blur, a Sobel edge detector and a threshold, implemented with OpenMP, MPI and CUDA. It answers two questions of the assignment: do all implementations produce the same mask, and do fusing the stages and limiting the transfers lower the latency of a frame. Every number comes from one run of `scripts/run_experiments.sh`, stored in [`results/experiments`](../results/experiments), and can be reproduced with `scripts/reproduce.sh`. The Polish version of the report is [`sprawozdanie.md`](sprawozdanie.md).

**Summary.** All engines give byte-identical masks in every measured case. On an RTX 4060 the fused kernel F3 computes a 1080p mask with a P95 of 1.04 ms, 49 times faster than one CPU core and 12 times faster than OpenMP on 12 threads; keeping the data on the GPU lowers the latency 2.4 times compared with copying every intermediate image, and fusing the stages lowers it by another 38 %. The whole program, however, reaches only about 24 frames per second at 1080p, because decoding and encoding the video take about 88 % of its time.

## Setup

All measurements ran on one desktop computer under Windows 11 with WSL 2 (Ubuntu 26.04, kernel 6.6.87):

| Part | Value |
| --- | --- |
| CPU | AMD Ryzen 5 8400F, 6 cores, 12 threads |
| RAM | 31 GB available to WSL |
| GPU | NVIDIA GeForce RTX 4060, 8 GB, driver 621.14; `cudaGetDeviceProperties` reports one copy engine under WSL |
| GPU clocks | locked with `nvidia-smi -lgc 2400,2400` and `-lmc 8501,8501`, reported as P2, 2400 MHz (graphics) and 8251 MHz (memory) |
| Compilers | GCC 15.2 with `-O3`, CUDA 13.3, Open MPI 5.0.10 |
| Video | FFmpeg 8.0.1 (libavcodec 62.11), libx264 for the output videos |

Why the GPU clocks were locked is described in [GPU clocks](#gpu-clocks-and-power-saving) below.

The manifest of every stage records the machine, the build flags and the GPU state, so that every result can be tied to the conditions it was measured in.

## Data

The correctness stage uses synthetic frames of odd sizes, 7×5, 33×17, 97×61 and 641×359, with strong noise over a test picture, so that every threshold finds edges and no size divides into GPU tiles or equal blocks of rows.

The measurements use three natural scenes of 250 frames each:

| Scene | Content | Source |
| --- | --- | --- |
| `crowd_run` | many fine edges in motion: a crowd of runners | Xiph test media, SVT sequence, 3840×2160 at 50 Hz |
| `old_town_cross` | a calmer picture: a slow pan over a city | Xiph test media, SVT sequence, 3840×2160 at 50 Hz |
| `own` | an own short recording of a table with books, from a USB webcam | 864×480 at 15 Hz |

Every scene was scaled once to 640×480 (cropped to 4:3), 1280×720, 1920×1080 and 3840×2160, encoded as an H.264 video and decoded into gray8 PGM frames by the program itself (`scripts/prepare_data.sh`). The own recording is a webcam picture of 864×480, because a webcam passed into WSL over USB/IP delivers no larger frames, so its higher resolutions are upscaled and contain no finer detail. Each data set has a `manifest.json` with its source, size, frame count and the SHA-256 of its frames, and `results/experiments/data.txt` ties the results to these checksums.

## Engines

The pipeline is a Gaussian blur (σ = 1, radius 3), a Sobel filter and a threshold (T = 100), computed in integers under the result contract of the README, so that every engine must give the same bytes. Its intermediate images are A, the horizontal blur (2 bytes per pixel), B, the blurred image (1 byte), and D, the edge strength (4 bytes):

| Engine | How it works |
| --- | --- |
| `seq` | the reference, one core, row by row |
| `omp` | OpenMP, the rows of each stage split between 12 threads |
| MPI | `seq` in several processes, each with its own frames of a batch |
| CUDA R | one kernel per stage, every intermediate image copied to the host and back |
| CUDA S | one kernel per stage, intermediate images stay on the GPU |
| CUDA F1 | Sobel and threshold fused into one kernel |
| CUDA F2 | vertical blur, Sobel and threshold fused, on tiles in shared memory |
| CUDA F3 | the whole pipeline in one kernel |

F2 and F3 split the frame into tiles of 32×16 pixels by default; stage C also measures tiles of 16×16, 32×8 and 64×8. `pipeline_cuda` can keep 1 to 3 frames in flight; each such slot has its own GPU buffers and CUDA stream, so that the copy of one frame overlaps the kernels of another.

## The programs at work

The program `pipeline` reads a video, computes the mask of every frame and draws its edges on the picture, which it encodes into the overlay video:

![A frame of the input, its mask and the overlay video](figures/screens/overlay.jpg)

*A frame of `crowd_run` at 1080p processed by `pipeline --engine cuda --variant F3 --overlay`: the input frame, the edge mask and the frame of the overlay video.*

The live prototype `pipeline_live` does the same with the picture of a camera and shows the result in a window:

![The live prototype with a USB camera](figures/screens/live_camera.png)

*`pipeline_live` with a USB webcam at 640×480 and the OpenMP engine: the edges drawn on the camera picture and the mask view (key m). The status line shows the frame rate, the latency of the last frame, the dropped frames and the threshold.*

![Output of the tests and of the programs](figures/screens/terminal.png)

*An example run of the tests and of the programs on the 1080p frames of `crowd_run`, with the default GPU power mode, so its times differ from the measurements below. The masks of the CUDA engine and of MPI are identical.*

## How the measurements were made

Three times are measured for every frame:

| Measure | From | To |
| --- | --- | --- |
| C, computation time | before the first filter | after the threshold, data in the memory of the computing device; GPU events around the kernels |
| L, mask latency | the frame is available | the host notices the finished mask |
| Pipeline time | opening the input video | closing the overlay video, after the last mask file |

For variant R the events also enclose the copies between its kernels, so its C is the kernels plus those copies. The computation FPS is 1000·N / ΣC when frames do not overlap and N divided by the duration of the run when several slots overlap them. Because C counts only the kernels on the GPU, the tables also give the throughput, N divided by the duration of the run, which includes the copies and the host work for every engine. The pipeline FPS is the number of frames divided by the pipeline time.

Frames arrive in one of two ways. At maximum rate the next frame is available as soon as the previous one has been handed over, which measures throughput. Under camera emulation at 30 or 60 Hz frame i is available at t0 + i/f whether or not the program is ready, so waiting in the queue counts into its latency. No frame is ever dropped.

### GPU clocks and power saving

The first run of the experiments was made with the GPU in its default power mode and had to be repeated. The Windows driver keeps the card in its power-saving state P8 as long as CUDA work arrives in short bursts with pauses between them, and raises the clocks only after a longer stretch of full load; during the experiments `nvidia-smi` showed P8 and about 375 MHz under this load, against up to 3105 MHz the card supports (these readings were not stored with the results). One frame of this pipeline is exactly such a short burst: at 640×480 the kernels take a fraction of a millisecond, after which the GPU waits for the host. Which clock a run got therefore depended on the moment, not on the variant.

The stage B summaries of that run are kept in [`results/unlocked-clocks`](../results/unlocked-clocks). On the main scene the kernels of every CUDA variant took about the same, slow time at small sizes, and at 3840×2160 the same variant was fast in some repeats and twice as slow in others:

| Resolution | Variant | Kernels per frame, 5 runs, default power mode [ms] | Kernels per frame, locked clocks [ms] |
| --- | --- | --- | --- |
| 640×480 | S | 1.11–1.14 | 0.23 |
| 640×480 | F3 | 1.00–1.03 | 0.12 |
| 1920×1080 | S | 1.46–1.50 | 1.16–1.18 |
| 1920×1080 | F3 | 0.91–1.00 | 0.56–0.57 |
| 3840×2160 | S | 3.87–8.25 | 4.55–4.58 |
| 3840×2160 | F3 | 1.74–3.71 | 2.07–2.08 |

The kernel time is the time between GPU events around the kernels of a frame, the mean over the 1000 measured frames of a run, given here from the fastest to the slowest of the 5 runs of `crowd_run`. With the clocks locked the 5 runs of a variant differ by less than 2 % at 1080p and 2160p and by up to 3.3 % at 640×480.

The other two scenes, measured later in the same run with the same code, gave kernels six to eight times faster at 640×480, because the driver had raised the clock by then. Such numbers compare power states rather than variants, so that run was discarded, and the experiments were repeated with the clocks locked from Windows by `nvidia-smi -lgc 2400,2400` and `nvidia-smi -lmc 8501,8501`; the manifests record the state `P2, 2400 MHz, 8251 MHz` at the start of every stage.

This has three consequences for the conclusions. First, the GPU numbers below are those of a card kept ready, and an AR application whose GPU is allowed to save power between frames will see longer latencies than these, mostly at small resolutions, where a frame is too short to wake the card up. Second, for such an application the power mode of the GPU (for example "prefer maximum performance" in the driver) can matter more than the choice between fused and separate kernels. Third, 2400 MHz is below the highest clock the card reaches by itself: in the fastest default-mode runs at 3840×2160 S took 3.87 ms and F3 1.74 ms on the kernels, against 4.57 and 2.07 ms locked, so the locked GPU numbers are about 15 to 19 % slower than the best the card can do and the speedups over the CPU are conservative.

### Protocol

Every run decodes its frames into RAM before the clock starts, runs 100 warm-up frames and measures 1000 more, cycling through the 250 frames of the scene, so that each frame is used four times. The main comparisons ran 5 times and the others 3 times, in a different random order each time; scenes other than `crowd_run` ran once, as a check that the content does not change the times. Every table gives the median over the runs and, where useful, the range from the fastest to the slowest run, which is a range, not a confidence interval. P95 is the element number ⌈0.95·N⌉ of the sorted latencies (NumPy `inverted_cdf`). Every mask is compared with the reference after the clock stops.

## Correctness

Constant images and single edges are checked by the unit tests in `ctest`: constant images of 0, 127 and 255 stay unchanged and have no edges even at T = 0, a vertical, a horizontal and a diagonal step give the edges and derivatives computed by hand, an impulse in the centre, a corner and next to the border gives the expected blur, and an edge next to the border shows the border rule (reflect101); every engine is then compared with the reference on these and on random images.

Stage A ran every engine on the synthetic frames at thresholds 0, 50, 100 and 200: `seq`, `omp`, CUDA R, S and F1, F2 and F3 with each of the four tiles, S with two slots, and MPI with 2 and 4 processes. Every mask of every engine equals the reference, and the masks of every size and threshold contain edges, from 67 edge pixels in the 10 frames of 7×5 at T = 200 to 2.3 million, nearly every pixel, in the 10 frames of 641×359 at T = 0, so no comparison was between empty images. The blurred image and both Sobel derivatives of OpenMP are byte-identical to those of the reference; the GPU keeps its intermediate images in device memory, so for it the masks are compared, at every threshold, here and on random images in `ctest`, which passed all 154 tests. In stages B to E no measured frame of any engine, scene, resolution, radius, tile or slot count differed from the reference in a single pixel; stage F measures the whole program and does not compare its masks.

## Main table

*Mask latency from the moment the frame is available until the host notices the finished mask, frames at maximum rate (the next frame is available as soon as the previous one has been handed over). Scene `crowd_run`, σ = 1, r = 3, T = 100, tile 32×16; median of 5 runs of 1000 frames after 100 warm-up frames, P95 with the range over the runs. Compute FPS is 1000·N / ΣC, which for the GPU counts the kernels (for R also its intermediate copies), and for the two-slot rows the throughput, because their frames overlap; throughput counts the whole run including copies; pipeline FPS is the whole program of stage F with a video file in and the masks and an overlay video out, which has no two-slot mode, hence the dash.*

| Variant | Resolution | Compute FPS | Throughput FPS | Pipeline FPS | Mask P50 [ms] | Mask P95 [ms] (range) | Differing pixels | Resources |
|---|---|---|---|---|---|---|---|---|
| seq | 480p | 138 | 138 | 71.5 | 7.163 | 7.856 (7.814–7.988) | 0 | 1 thread |
| omp | 480p | 635 | 635 | 50.9 | 1.455 | 1.896 (1.860–2.368) | 0 | 12 threads |
| CUDA R | 480p | 1 336 | 1 119 | 109.5 | 0.860 | 0.929 (0.915–0.930) | 0 | 1 slot |
| CUDA S | 480p | 4 390 | 2 646 | 122.3 | 0.347 | 0.365 (0.361–0.407) | 0 | 1 slot |
| CUDA F1 | 480p | 4 495 | 2 642 | 123.2 | 0.346 | 0.365 (0.361–0.402) | 0 | 1 slot |
| CUDA F2 | 480p | 5 393 | 2 948 | 123.4 | 0.308 | 0.325 (0.320–0.366) | 0 | 1 slot |
| CUDA F3 | 480p | 8 081 | 3 608 | 124.0 | 0.248 | 0.264 (0.263–0.270) | 0 | 1 slot |
| seq | 720p | 45.7 | 45.7 | 25.1 | 21.656 | 22.825 (22.777–22.970) | 0 | 1 thread |
| omp | 720p | 211 | 211 | 29.1 | 4.490 | 5.535 (5.172–6.668) | 0 | 12 threads |
| CUDA R | 720p | 580 | 494 | 46.8 | 1.932 | 1.994 (1.985–2.071) | 0 | 1 slot |
| CUDA S | 720p | 1 811 | 1 151 | 49.6 | 0.779 | 0.803 (0.797–0.857) | 0 | 1 slot |
| CUDA F1 | 720p | 1 844 | 1 148 | 49.3 | 0.780 | 0.800 (0.799–0.803) | 0 | 1 slot |
| CUDA F2 | 720p | 2 248 | 1 300 | 50.2 | 0.678 | 0.699 (0.697–0.710) | 0 | 1 slot |
| CUDA F3 | 720p | 3 630 | 1 669 | 50.2 | 0.508 | 0.533 (0.528–0.536) | 0 | 1 slot |
| seq | 1080p | 20.3 | 20.3 | 11.4 | 49.051 | 50.618 (50.523–50.908) | 0 | 1 thread |
| omp | 1080p | 95.8 | 95.8 | 16.2 | 10.113 | 12.526 (12.017–13.732) | 0 | 12 threads |
| CUDA R | 1080p | 280 | 239 | 22.5 | 3.957 | 4.055 (3.997–4.157) | 0 | 1 slot |
| CUDA S | 1080p | 857 | 548 | 23.9 | 1.597 | 1.680 (1.634–1.820) | 0 | 1 slot |
| CUDA F1 | 1080p | 876 | 555 | 23.8 | 1.578 | 1.632 (1.611–1.815) | 0 | 1 slot |
| CUDA F2 | 1080p | 1 066 | 629 | 24.0 | 1.370 | 1.415 (1.399–1.477) | 0 | 1 slot |
| CUDA F3 | 1080p | 1 768 | 820 | 24.2 | 0.999 | 1.042 (1.035–1.062) | 0 | 1 slot |
| CUDA S, overlap | 1080p | 774 | 774 | – | 2.356 | 2.416 (2.394–2.443) | 0 | 2 slots |
| seq | 2160p | 5.1 | 5.1 | 2.7 | 196.461 | 199.968 (199.598–221.225) | 0 | 1 thread |
| omp | 2160p | 23.4 | 23.4 | 4.5 | 40.978 | 50.152 (45.504–52.057) | 0 | 12 threads |
| CUDA R | 2160p | 73.8 | 62.7 | 5.4 | 14.926 | 15.192 (15.091–15.211) | 0 | 1 slot |
| CUDA S | 2160p | 219 | 142 | 5.6 | 6.040 | 6.195 (6.036–6.248) | 0 | 1 slot |
| CUDA F1 | 2160p | 230 | 146 | 5.6 | 5.817 | 6.034 (5.835–6.100) | 0 | 1 slot |
| CUDA F2 | 2160p | 281 | 167 | 5.7 | 5.005 | 5.194 (5.040–5.294) | 0 | 1 slot |
| CUDA F3 | 2160p | 482 | 221 | 5.7 | 3.574 | 3.648 (3.571–3.665) | 0 | 1 slot |
| CUDA S, overlap | 2160p | 198 | 198 | – | 9.105 | 9.475 (9.355–9.592) | 0 | 2 slots |

The two-slot rows come from stage D. Every engine is far faster than the sequential reference: at 1080p OpenMP has a 4 times lower P95, CUDA S 30 times and F3 49 times. Compared with the 16.7 ms period of a 60 Hz camera, the P95 at maximum rate of the sequential engine fits only at 480p, that of OpenMP up to 1080p, and that of variants S to F3 at every resolution, including 2160p. Under real camera emulation, measured for S in stage D, P95 grows by 0.6 to 1.1 ms and stays well within the period; R at 2160p, with 15.2 ms at maximum rate, leaves too little margin to be sure. The pipeline FPS is the exception: there all GPU variants give practically the same number, which is examined in [the whole program](#whole-program-and-auxiliary-costs).

![P95 of the CUDA variants by resolution](figures/p95_resolution.png)

*P95 of the mask latency (log scale) of variants S, F1, F2 and F3 by resolution, `crowd_run`, maximum rate, 1 slot; the bars show the range over 5 runs; S lies under F1.*

## Transfers and fused kernels (H1, H2)

**H1 – keeping the data on the GPU lowers the latency: supported at every resolution and in every scene.** Variant R copies A, B and D to the host and back after every stage, which at 1080p moves about 33 MB per frame instead of the 4 MB of the input and the mask. Its P95 is 2.4 to 2.5 times that of S in `crowd_run` and 2.2 to 2.6 times in all scenes: 0.93 against 0.37 ms at 480p and 15.2 against 6.2 ms at 2160p. In the whole program R is also the only GPU variant with a visibly lower pipeline FPS (22.5 against 23.9 at 1080p).

**H2 – fusing stages shortens the kernels and lowers P95: supported for F2, only marginal for F1.** F1 removes the image D of 4 bytes per pixel and one kernel launch, but in `crowd_run` its kernels are only 2 to 5 % shorter than those of S and its P95 at most 3 % lower; in 4 of the 8 single-run checks on the other scenes its P95 was higher, by 0.2 to 7 %. F2, which also keeps the vertical blur in shared memory, shortens the kernels by 18 to 22 % and lowers P95 by 11 to 16 % in `crowd_run` (1.42 against 1.68 ms at 1080p), and by 11 to 21 % in the single runs of the other scenes. The masks are identical in all cases. That F1 gains so little while F2 gains a fifth suggests that the cost of S lies mainly in the vertical blur, which reads 7 rows of A from global memory for every pixel, and not in writing and reading D.

A part of the latency is not computation at all. At 480p the kernels of F3 take 0.12 ms, but the throughput is only 3608 frames per second, so about 0.15 ms per frame goes to the copies and the host; at 2160p the copies of 8 MB in and 8 MB out cost about 2.4 ms. This is why the speedup of fusion in latency is smaller than in kernel time.

## Fusion, radius and tiles (H3)

Stage C measured S, and F2 and F3 with every tile, at 1080p and 2160p, with r = 3, 6, 9 at σ = 1, 2, 3. Kernel time per frame (mean over 1000 frames, median of 3 runs); every mask identical to the reference:

| Resolution | Radius | S [ms] | Fastest F2 [ms] | Fastest F3 [ms] | Slowest F3 [ms] | F3/F2 |
|---|---|---|---|---|---|---|
| 1080p | 3 | 1.163 | 0.939 (32x16) | 0.565 (32x16) | 0.636 (32x8) | 0.60 |
| 1080p | 6 | 1.178 | 0.959 (32x16) | 0.627 (32x16) | 0.785 (32x8) | 0.65 |
| 1080p | 9 | 1.225 | 1.000 (32x16) | 0.737 (32x16) | 0.921 (32x8) | 0.74 |
| 2160p | 3 | 4.573 | 3.559 (32x16) | 2.082 (32x16) | 2.391 (32x8) | 0.58 |
| 2160p | 6 | 4.635 | 3.645 (32x16) | 2.318 (32x16) | 2.977 (32x8) | 0.64 |
| 2160p | 9 | 4.766 | 3.792 (32x16) | 2.746 (32x16) | 3.533 (32x8) | 0.72 |

The full table with every tile and P95 is in [`tables.md`](../results/experiments/tables.md).

**H3 – F3 may lose to F2 at a larger radius or with a bad tile: not observed in the measured range, but the trend points that way.** F3 won in all 24 combinations of resolution, radius and tile. Its advantage shrinks with the radius, however: from 2160p r = 3 to r = 9 the kernels of the best F3 grow by 32 %, those of the best F2 by 7 %, because F3 loads and blurs horizontally a margin of r + 1 pixels around every tile, while F2 takes the horizontal blur once from global memory. With the worst tile, 32×8, F3 is only 7 % faster than F2 at 2160p r = 9 (3.53 against 3.79 ms). Extending the measured trends in straight lines would make F2 faster than F3 with tile 32×8 from about r = 11, while with tile 32×16 F3 would stay ahead up to the largest radius the contract allows, r = 15; this is an extrapolation, not a measurement, and the growth of F3 is steeper than linear. The fastest tile was 32×16 for both F2 and F3 in every case, so the default is right for this card.

![Kernel time by radius](figures/fusion_radius.png)

*Kernel time per frame by blur radius, `crowd_run`, maximum rate, 1 slot: S, the fastest F2 tile and the fastest and slowest F3 tile.*

## Overlapping transfers with computation (H4)

Stage D ran variant S with 1, 2 and 3 slots at 1080p and 2160p, at maximum rate (5 runs) and with a 30 and 60 Hz camera (3 runs).

| Resolution | Frame rate | Slots | Throughput FPS | P50 [ms] | P95 [ms] | Max [ms] | Queue wait P95 [ms] | Late frames | Wrong frames |
|---|---|---|---|---|---|---|---|---|---|
| 1080p | max | 1 | 546 | 1.596 | 1.690 | 2.414 | 0.000 | 0 | 0 |
| 1080p | max | 2 | 774 | 2.356 | 2.416 | 3.122 | 0.000 | 0 | 0 |
| 1080p | max | 3 | 769 | 3.081 | 4.657 | 5.211 | 0.000 | 0 | 0 |
| 1080p | 30 Hz | 1 | – | 1.950 | 2.307 | 2.822 | 0.296 | 0 | 0 |
| 1080p | 30 Hz | 2 | – | 1.940 | 2.252 | 3.023 | 0.304 | 0 | 0 |
| 1080p | 30 Hz | 3 | – | 1.983 | 2.299 | 2.786 | 0.321 | 0 | 0 |
| 1080p | 60 Hz | 1 | – | 1.959 | 2.289 | 3.031 | 0.260 | 0 | 0 |
| 1080p | 60 Hz | 2 | – | 1.949 | 2.256 | 2.763 | 0.290 | 0 | 0 |
| 1080p | 60 Hz | 3 | – | 1.949 | 2.260 | 2.797 | 0.284 | 0 | 0 |
| 2160p | max | 1 | 142 | 6.013 | 6.150 | 6.746 | 0.000 | 0 | 0 |
| 2160p | max | 2 | 198 | 9.105 | 9.475 | 9.908 | 0.000 | 0 | 0 |
| 2160p | max | 3 | 196 | 11.032 | 18.264 | 18.642 | 0.000 | 0 | 0 |
| 2160p | 30 Hz | 1 | – | 6.719 | 7.229 | 7.941 | 0.967 | 0 | 0 |
| 2160p | 30 Hz | 2 | – | 6.710 | 7.173 | 7.813 | 0.902 | 0 | 0 |
| 2160p | 30 Hz | 3 | – | 6.750 | 7.217 | 8.323 | 0.907 | 0 | 0 |
| 2160p | 60 Hz | 1 | – | 6.643 | 7.049 | 7.727 | 0.735 | 0 | 0 |
| 2160p | 60 Hz | 2 | – | 6.659 | 6.941 | 7.888 | 0.745 | 0 | 0 |
| 2160p | 60 Hz | 3 | – | 6.669 | 7.034 | 7.650 | 0.715 | 0 | 0 |

**H4 – two slots raise the FPS, and their effect on P95 depends on the rate of frames: supported.** At maximum rate two slots raise the throughput by 42 % at 1080p (774 against 546 frames per second) and by 39 % at 2160p, because the upload of one frame runs while the kernels of the other compute. A third slot adds nothing: this GPU reports one copy engine under WSL, so uploads and downloads probably cannot overlap each other. The price is latency: every frame now waits behind the kernels of the previous one, and P95 rises from 1.69 to 2.42 ms with two slots and to 4.66 ms with three. With a camera of 30 or 60 Hz a frame arrives every 33.3 or 16.7 ms, longer than one frame takes, so a second slot never gets a frame to overlap: P95 changes by at most 2.4 %, which is within the spread of the runs, and no frame was late. Overlap therefore pays only when frames come faster than one slot can process them, for example a 2160p stream above 140 Hz or a batch of recorded frames.

![FPS and P95 by number of slots](figures/slots.png)

*Throughput at maximum rate and P95 of the mask latency by number of slots, variant S, `crowd_run`.*

## Latency over time

![Distribution of the latency](figures/latency_distribution.png)

*Cumulative distribution of the mask latency (share of frames with at most the given latency, log scale), 1080p, `crowd_run`, maximum rate, the first of the 5 runs of every engine, 1000 measured frames; S lies under F1.*

The distributions of the GPU variants and of the sequential engine are narrow: P95 is at most about 5 % above the median. OpenMP has a long tail, P95 24 % above its median at 1080p. Its 12 threads share 6 cores with the rest of the system, and a single delayed thread delays the whole frame at the next barrier, which is the likely cause.

![Latency of every frame](figures/frame_times.png)

*Latency of every frame in processing order (log scale) of seq, OpenMP, S and F3, 1080p, `crowd_run`, maximum rate, the first run; the gray band is the warm-up.*

The first frames are slower for the parallel engines: CUDA S takes 3.3 ms instead of 1.6 ms for its first frame and F3 2.5 instead of 1.0, probably because CUDA loads a kernel at its first launch, and OpenMP needs about 100 frames before its threads settle (the sequential engine has no such start), which justifies the 100 warm-up frames. Isolated peaks of 2 to 4 ms in the GPU variants come mostly from outside the kernels: in 4 of the 5 largest peaks of S and in all 5 of F3 the kernels took their usual time.

## Whole program and auxiliary costs

Stage F runs the whole program on a video file: decoding, the engine, writing the mask files and encoding the overlay video with libx264, timed from opening the input to closing the output. Shares of the pipeline time, `crowd_run`, median of 3 runs of the 250 frames of the video:

| Scene | Resolution | Engine | Pipeline FPS | Decode % | Engine % | Masks % | Overlay video % | Other % |
|---|---|---|---|---|---|---|---|---|
| crowd_run | 480p | cuda F1 | 123.2 | 51 | 17 | 4 | 28 | 1 |
| crowd_run | 480p | cuda F2 | 123.4 | 51 | 16 | 3 | 29 | 1 |
| crowd_run | 480p | cuda F3 | 124.0 | 51 | 16 | 4 | 29 | 1 |
| crowd_run | 480p | cuda R | 109.5 | 48 | 21 | 3 | 27 | 1 |
| crowd_run | 480p | cuda S | 122.3 | 51 | 17 | 4 | 29 | 0 |
| crowd_run | 480p | omp | 50.9 | 22 | 62 | 2 | 14 | 0 |
| crowd_run | 480p | seq | 71.5 | 28 | 53 | 2 | 17 | 0 |
| crowd_run | 720p | cuda F1 | 49.3 | 56 | 10 | 4 | 29 | 0 |
| crowd_run | 720p | cuda F2 | 50.2 | 57 | 10 | 4 | 29 | 0 |
| crowd_run | 720p | cuda F3 | 50.2 | 57 | 9 | 4 | 30 | 0 |
| crowd_run | 720p | cuda R | 46.8 | 53 | 16 | 4 | 27 | 0 |
| crowd_run | 720p | cuda S | 49.6 | 57 | 10 | 4 | 29 | 1 |
| crowd_run | 720p | omp | 29.1 | 32 | 46 | 3 | 19 | 0 |
| crowd_run | 720p | seq | 25.1 | 27 | 55 | 2 | 15 | 1 |
| crowd_run | 1080p | cuda F1 | 23.8 | 59 | 7 | 4 | 29 | 0 |
| crowd_run | 1080p | cuda F2 | 24.0 | 60 | 7 | 4 | 29 | 0 |
| crowd_run | 1080p | cuda F3 | 24.2 | 60 | 6 | 4 | 29 | 0 |
| crowd_run | 1080p | cuda R | 22.5 | 56 | 13 | 4 | 27 | 1 |
| crowd_run | 1080p | cuda S | 23.9 | 59 | 7 | 4 | 29 | 1 |
| crowd_run | 1080p | omp | 16.2 | 39 | 37 | 4 | 20 | 0 |
| crowd_run | 1080p | seq | 11.4 | 27 | 57 | 2 | 14 | 0 |
| crowd_run | 2160p | cuda F1 | 5.6 | 65 | 5 | 5 | 26 | 0 |
| crowd_run | 2160p | cuda F2 | 5.7 | 65 | 4 | 5 | 26 | 0 |
| crowd_run | 2160p | cuda F3 | 5.7 | 65 | 3 | 5 | 26 | 0 |
| crowd_run | 2160p | cuda R | 5.4 | 61 | 10 | 5 | 24 | 0 |
| crowd_run | 2160p | cuda S | 5.6 | 65 | 5 | 5 | 26 | 0 |
| crowd_run | 2160p | omp | 4.5 | 51 | 25 | 4 | 20 | 0 |
| crowd_run | 2160p | seq | 2.7 | 31 | 55 | 2 | 12 | 0 |

![Phases of the whole program](figures/pipeline_phases.png)

*Time per frame of each phase of the whole program, `crowd_run`, 1080p and 2160p. The engine phase of the GPU variants includes creating the CUDA context at the first frame.*

With any GPU variant the engine takes only 3 to 21 % of the time, and decoding (48 to 65 %) and encoding the overlay video (24 to 30 %) decide the FPS, so the GPU variants other than R differ by less than 2 %. The whole program reaches about 24 frames per second at 1080p and 5.7 at 2160p, far below the 820 and 221 frames per second of variant F3 alone. Speeding up the filters further would not help this program; a hardware video decoder and encoder (NVDEC and NVENC) or a picture taken directly from a camera would.

OpenMP is slower in the whole program than its compute FPS suggests, and at 480p even slower than the sequential engine (51 against 72 frames per second). Its 12 threads probably compete with the threads of the FFmpeg decoder and encoder for the same 6 cores; this was not measured separately. From 720p on, where a frame takes longer to filter, OpenMP gains again (16.2 against 11.4 frames per second at 1080p).

## MPI batch (H5)

Stage E splits a batch of the 250 frames of `crowd_run` at 1080p between processes, each running the sequential engine on its frames, one process per physical core. The batch time is that of the slowest process (`MPI_Reduce` with `MPI_MAX`) and includes reading the frames and writing the masks; median of 5 runs, masks identical to the reference in every run.

| Processes | Nodes | Frames | Batch time [s] | FPS | Speedup | Efficiency | Masks identical |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 250 | 12.790 | 19.5 | 1.00 | 1.00 | yes |
| 2 | 1 | 250 | 6.722 | 37.2 | 1.90 | 0.95 | yes |
| 3 | 1 | 250 | 4.629 | 54.0 | 2.76 | 0.92 | yes |
| 4 | 1 | 250 | 3.597 | 69.5 | 3.56 | 0.89 | yes |
| 6 | 1 | 250 | 2.719 | 91.9 | 4.70 | 0.78 | yes |

![MPI speedup](figures/mpi_speedup.png)

*Speedup of the batch by number of processes, 1080p batch of 250 frames, one node.*

**H5 – MPI speeds up the batch up to a limit set by the CPU, reading, writing or communication: supported.** The speedup grows almost linearly to 3.56 with 4 processes (efficiency 0.89) and reaches 4.70 with 6, where the efficiency falls below 0.8. With one process per physical core the processes share the L3 cache, the memory bandwidth and the power budget of the CPU, whose clock drops when all cores work; these are the likely limits. The communication, reading the frames and writing the masks were not timed separately; reading comes from the page cache, which the script fills before every run. The communication consists of one broadcast of the weights and one reduction of the times. MPI shortens the batch, not the latency of a frame: every frame is still computed by the sequential engine in about 50 ms.

## Scenes

The content of the picture does not change the times: P95 of the sequential engine and of F3 differs between the three scenes by at most about 3 %. The other scenes ran once, so single runs differ more, up to 14 % for S at 480p, and OpenMP varies from run to run more than between scenes.

| Scene | Resolution | seq P95 | omp P95 | CUDA S P95 | CUDA F3 P95 |
|---|---|---|---|---|---|
| crowd_run | 480p | 7.856 | 1.896 | 0.365 | 0.264 |
| crowd_run | 720p | 22.825 | 5.535 | 0.803 | 0.533 |
| crowd_run | 1080p | 50.618 | 12.526 | 1.680 | 1.042 |
| crowd_run | 2160p | 199.968 | 50.152 | 6.195 | 3.648 |
| old_town_cross | 480p | 7.980 | 2.884 | 0.370 | 0.267 |
| old_town_cross | 720p | 23.273 | 5.283 | 0.806 | 0.542 |
| old_town_cross | 1080p | 50.819 | 14.245 | 1.635 | 1.065 |
| old_town_cross | 2160p | 199.497 | 47.852 | 6.123 | 3.706 |
| own | 480p | 7.929 | 1.837 | 0.415 | 0.261 |
| own | 720p | 22.792 | 6.753 | 0.804 | 0.533 |
| own | 1080p | 50.723 | 11.854 | 1.610 | 1.075 |
| own | 2160p | 201.570 | 46.676 | 6.093 | 3.607 |

## Conclusions

On this machine, an RTX 4060 with locked clocks next to a 6-core Ryzen 5 8400F, and for σ = 1, r = 3, T = 100 on the natural scenes at maximum rate unless stated otherwise, every way of running the pipeline gives the same masks, and each change of the way of execution below lowers P95 with an identical result:

- **OpenMP** on 12 threads lowers P95 about 4 times compared with one core at every resolution from 480p to 2160p (at 1080p 12.5 against 50.6 ms).
- **The GPU**, in variants S to F3, lowers P95 by 20 to 55 times compared with one core and by 5 to 14 times compared with OpenMP; variant R only by 8 to 13 times and 2 to 3 times.
- **Keeping the data on the GPU** lowers P95 by 2.4 to 2.5 times compared with copying every intermediate image (variant S against R), at every resolution from 480p to 2160p.
- **Fusing stages** pays when it removes reading from global memory: F2 lowers P95 by 11 to 16 % and F3 by 28 to 41 % compared with S (at 2160p r = 3: S 6.20 ms, F2 5.19 ms, F3 3.65 ms). Fusing only Sobel with the threshold (F1) lowers P95 by 0 to 3 %.
- **F3 stays the fastest variant** up to radius 9 with any of the four tiles, but its lead shrinks with the radius, and with tile 32×8 at 2160p r = 9 it is only 7 % ahead of F2.
- **Two slots** raise the throughput at maximum rate by about 40 % but also raise P95 by 43 to 54 %, and with a 30 or 60 Hz camera they change nothing; a third slot adds nothing with one copy engine.
- **The whole program** is limited by video decoding and encoding on the CPU: every GPU variant gives about 24 frames per second at 1080p, so the choice of the fused variant does not show there.
- **MPI** speeds up a batch of 250 frames at 1080p 4.7 times with 6 processes on one node (efficiency 0.78), but does not shorten the latency of a frame.
- **The power mode of the GPU** matters as much as the variant: with the default mode the same kernels took up to 8 times longer at small frames, so a real application has to keep the GPU at its clocks or accept longer latencies than those measured here.

## Reproducing the results

`scripts/reproduce.sh` prepares the data, runs the validation (stage A, including `ctest`), the measurement series (stages B to E) and the overlay demonstration (stage F, whose videos stay in `out/demo`), checks the hypotheses and makes the figures and tables. The steps can also be run one by one:

```sh
OWN_VIDEO=recording.mp4 scripts/prepare_data.sh          # data/experiments, about 15 GB
OUT=results/<run> scripts/run_experiments.sh             # about 3 hours on this machine
python3 tools/hypotheses.py results/<run>                # hypotheses.csv
python3 tools/report.py results/<run> report             # figures and tables.md
```

The scripts expect a configured build and do not lock the GPU clocks, because that needs administrator rights in Windows; lock them before the run (`nvidia-smi -lgc 2400,2400` and `nvidia-smi -lmc 8501,8501`) and reset them afterwards with `nvidia-smi -rgc` and `nvidia-smi -rmc`. `scripts/reproduce.sh` prints the GPU state at the start, and every stage manifest records it.

