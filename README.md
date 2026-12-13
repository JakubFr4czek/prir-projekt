# Image Pipeline for AR Overlays

This project builds an image-processing pipeline whose output can be used as an overlay in an augmented reality application. Each video frame goes through a Gaussian blur, a Sobel edge filter and a threshold, which produces a black-and-white mask of object edges.

The same pipeline is implemented in sequential, OpenMP, MPI and CUDA engines that return byte-identical results. The project then measures how much each engine lowers latency and raises throughput, and whether fusing pipeline stages and limiting data transfers on the GPU pays off.

![A video frame, its edge mask and the frame with the edges drawn as an overlay](report/figures/screens/overlay.jpg)

## How it works

Every engine computes the same three stages:

1. **Gaussian blur** smooths the image in two passes, first horizontally and then vertically, so that noise does not show up as edges.
2. **Sobel filter** measures how quickly brightness changes in every pixel.
3. **Threshold** marks a pixel as an edge when that change is strong enough.

The engines differ only in how they divide this work:

| Engine | How it works |
| --- | --- |
| `seq` | The reference engine. It processes the frame row by row on one core, and the other engines are checked against it. |
| `omp` | Splits the rows of a frame between CPU threads with OpenMP. |
| MPI | Splits a batch of frames between processes, each of which computes whole frames. |
| CUDA | Computes the frame on the GPU, in one of five variants described below. |

The CUDA variants show the cost of data transfers and the gain from fusing stages:

| Variant | Description |
| --- | --- |
| `R` | Sends every intermediate result back to the host and up again. |
| `S` | Keeps the intermediate results on the GPU and runs one kernel per stage. |
| `F1` | Fuses Sobel with the threshold. |
| `F2` | Also fuses the vertical blur, working on tiles kept in shared memory. |
| `F3` | Computes the whole pipeline in one kernel. |

`pipeline_cuda` can also keep several frames in flight at once, so that one frame is copied to or from the GPU while another is being computed.

The live prototype `pipeline_live` takes frames from a camera or a video file and draws the edges on the picture in real time. When the engine is slower than the camera, it skips old frames instead of falling behind, because in AR a late frame is worse than a missing one.

## Setup

You need a C++23 compiler, CMake 3.24 or newer, Ninja, pkg-config, OpenMP and the FFmpeg development libraries. The Python tools also need NumPy. The project builds on macOS and on Windows through WSL 2; the CUDA engine needs an NVIDIA GPU, so it runs only on Windows.

Clone the repository first. The first configuration downloads GoogleTest, so it needs internet access.

```sh
git clone https://github.com/JakubFr4czek/prir-projekt.git
cd prir-projekt
```

### macOS

Install the Xcode Command Line Tools (`xcode-select --install`) if you don't have them yet, then install the rest with Homebrew. `open-mpi` is needed only for the MPI engine and `opencv@4` only for the live prototype.

```sh
brew install cmake ninja pkg-config libomp ffmpeg numpy open-mpi opencv@4
```

Configure the build. Without the last three options you get the `seq` and `omp` engines only.

```sh
cmake -S . -B build -G Ninja -DOpenMP_ROOT="$(brew --prefix libomp)" \
    -DPIPELINE_WITH_MPI=ON -DPIPELINE_WITH_LIVE=ON \
    -DOpenCV_DIR="$(brew --prefix opencv@4)/lib/cmake/opencv4"
```

The first time `pipeline_live` opens the camera, macOS asks for permission to use it for the terminal.

### Windows

The project runs in Ubuntu under WSL 2, not as a native Windows program. Install it in PowerShell run as administrator and restart the computer when asked:

```powershell
wsl --install -d Ubuntu
```

In Ubuntu, install the build tools and libraries. `openmpi-bin` and `libopenmpi-dev` are needed only for the MPI engine and `libopencv-dev` only for the live prototype.

```sh
sudo apt update
sudo apt install build-essential cmake ninja-build pkg-config git python3-numpy \
    libavformat-dev libavcodec-dev libswscale-dev libavutil-dev \
    openmpi-bin libopenmpi-dev libopencv-dev
```

CUDA sources use C++23 when CMake and the CUDA compiler support it, or C++20 on toolchains such as NVCC 12.9. Shared CPU/GPU headers must also compile in that C++20 mode.

For the CUDA engine, install the NVIDIA graphics driver in Windows only; WSL uses it, and no driver is installed inside Ubuntu. Then install the CUDA Toolkit in Ubuntu from NVIDIA's repository for WSL-Ubuntu, following the steps on NVIDIA's CUDA download page, and add its compiler to the path:

```sh
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
```

Configure the build. Leave out `-DPIPELINE_WITH_CUDA=ON` on a computer without an NVIDIA GPU.

```sh
cmake -S . -B build -G Ninja -DPIPELINE_WITH_MPI=ON -DPIPELINE_WITH_CUDA=ON -DPIPELINE_WITH_LIVE=ON
```

The window of `pipeline_live` opens on the Windows desktop. A USB camera is not visible in WSL by default, so it has to be passed to it with [usbipd-win](https://github.com/dorssel/usbipd-win). Find the camera's bus ID and share it once, in PowerShell run as administrator:

```powershell
usbipd list
usbipd bind --busid <BUSID>
```

Then attach it to WSL while an Ubuntu window is open, and repeat this after every reconnection of the camera or restart of WSL. The camera then appears in Ubuntu as `/dev/video0`.

```powershell
usbipd attach --wsl --busid <BUSID>
```

### Build options

The engines other than `seq` are optional and are switched on when configuring, for example with `-DPIPELINE_WITH_MPI=ON`:

| Option | Default | Adds | Needs |
| --- | --- | --- | --- |
| `PIPELINE_WITH_OPENMP` | `ON` | the `omp` engine | OpenMP |
| `PIPELINE_WITH_VIDEO` | `ON` | video input and the overlay video | FFmpeg libraries |
| `PIPELINE_WITH_MPI` | `OFF` | `pipeline_mpi` | an MPI implementation |
| `PIPELINE_WITH_CUDA` | `OFF` | `pipeline_cuda` and the `cuda` engine | the CUDA Toolkit and an NVIDIA GPU |
| `PIPELINE_WITH_LIVE` | `OFF` | `pipeline_live` | OpenCV 4 |

## Commands

Run these from the repository root after configuring:

```sh
# Build, recompiling only what changed
cmake --build build

# Rebuild everything from scratch
cmake --build build --clean-first

# Remove compiled files
cmake --build build --target clean

# Run the tests
ctest --test-dir build
```

To reset the configuration as well, delete the build directory with `rm -rf build` and repeat the configure command from [Setup](#setup).

The programs read either a video file or a directory of grayscale PGM frames. Every program prints its options when run without them.

```sh
# Decode a video into PGM frames
./build/pipeline --input data/film.mp4 --dump-frames data/gray

# Compute the edge masks with the chosen engine
./build/pipeline --input data/gray --output out/seq --engine seq
./build/pipeline --input data/gray --output out/omp --engine omp

# Check that two engines give identical masks
python3 tools/compare.py out/seq out/omp

# Draw the edges on the video
./build/pipeline --input data/film.mp4 --output out/masks --overlay out/overlay.mp4

# MPI: frames, output, sigma, radius, threshold
mpirun -n 4 ./build/pipeline_mpi data/gray out/mpi 1 3 100

# CUDA: a chosen variant, with two frames in flight
./build/pipeline_cuda --input data/gray --output out/cuda --variant F3 --slots 2

# Live prototype with a camera or a video file
./build/pipeline_live --camera 0 --engine omp
```

`--sigma`, `--radius` and `--threshold` set the strength of the blur and the edge threshold. In `pipeline_live`, `+` and `-` change the threshold, `m` switches between the picture and the mask, and `q` or Esc quits.

## Measurements

Every frame is measured for its latency, the time from when the frame is available until its mask is ready, and for the time of the computation alone. A measurement can also emulate a camera that delivers frames at a fixed rate, so that the engines are compared under the same conditions as in a real application.

```sh
# Run all engines and configurations, repeated, in random order
scripts/run_measurements.sh

# Summarize a run: P50, P95 and maximum latency, FPS and late frames
python3 tools/analyze.py results/<run>
```

Each run is saved in its own directory in `results/`, together with a manifest of the hardware and software it ran on, because the numbers are not comparable without it.

## Project layout

| Directory | Contents |
| --- | --- |
| `include/pipeline/` | the interfaces shared by all engines |
| `src/common/` | the filter weights, file and video handling, measurement and the `pipeline` program |
| `src/seq/`, `src/omp/`, `src/mpi/`, `src/cuda/` | the engines |
| `src/live/` | the live prototype |
| `tests/` | the unit tests and the tests that compare every engine with the reference |
| `scripts/`, `tools/` | the measurement script, the analysis and the mask comparison |
| `results/` | the saved measurement runs |

## Result contract

The acceptance criterion is zero differing pixels between the engines. This contract defines what a correct result is, and every engine follows all five rules:

1. Every engine receives the same input bytes.
2. The filter weights are integers generated in one place.
3. All computations use integers, and rounding happens once, in one fixed place.
4. Pixels outside the image are read by one rule, at every stage.
5. A pixel is an edge when `gx² + gy² > T²` for the edge threshold `T`, with the strict `>` operator.

Integer computations need types that hold the largest value of every stage. The table lists them, and its symbols must be used throughout the code:

| Symbol | Meaning | Type | Largest value |
| --- | --- | --- | --- |
| `I` | input frame | `uint8_t` | 255 |
| `A` | result of the horizontal Gaussian pass, before division | `uint16_t` | 65,280 |
| `B` | blurred image, after rounding | `uint8_t` | 255 |
| `gx`, `gy` | change of brightness horizontally and vertically | `int` | ±1,020 |
| `D` | edge strength, `gx² + gy²` | `uint32_t` | 2,080,800 |
| `M` | output mask | `uint8_t` | 255 |

## Formatting and linting

Use clang-format and clang-tidy from LLVM 23.1.6. From the repository root, check the
format of the C++ and CUDA sources (replace `--dry-run --Werror` with `-i` to apply it):

```sh
git ls-files -z -- '*.cpp' '*.hpp' '*.cu' | xargs -0 clang-format --dry-run --Werror
```

The `format` GitHub Actions workflow runs the same check on every pull request. The commit that
reformatted the whole code base is listed in `.git-blame-ignore-revs`; GitHub skips it in blame
views, and `git config blame.ignoreRevsFile .git-blame-ignore-revs` does the same locally.

Add `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` to the CMake configuration for the engines you
want to check. With the resulting build directory, check the project's C++ translation units:

```sh
run-clang-tidy -p build "^$PWD/(src|tests)/.*[.]cpp$"
```

clang-tidy checks only host C++ translation units. The CUDA sources (`src/cuda/*.cu` and the
headers only they include, `kernels.hpp` and `frame_pipeline.hpp`) are formatted but not linted,
so keep their names consistent with the rules in `.clang-tidy` by hand.

To check for dangling pointers, references and views during compilation, use a separate
build with a Clang C++ compiler that supports
[`-Wlifetime-safety-permissive`](https://clang.llvm.org/docs/LifetimeSafety.html).
This starts with Clang's high-confidence checks.

```sh
cmake -S . -B build-lifetime -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
    -DPIPELINE_WITH_LIFETIME_ANALYSIS=ON -DPIPELINE_WITH_OPENMP=OFF \
    -DPIPELINE_WITH_VIDEO=OFF
cmake --build build-lifetime
```

Use the LLVM Clang on your PATH or give its full path in `CMAKE_CXX_COMPILER`. With the
option enabled, CMake checks the flag and reports an error if the compiler lacks it. The
warning applies to project C++ files and tests for the enabled engines. CUDA translation
units and third-party targets use their usual compiler options.

The formatter also covers CUDA kernels. Build with `PIPELINE_WITH_CUDA=ON` and run CTest
on a CUDA machine to check the device code and compare its results with the reference engine.
