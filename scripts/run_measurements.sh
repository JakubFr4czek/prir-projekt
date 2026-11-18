#!/usr/bin/env bash
# Reproduces a full measurement run and leaves in results/<run>/ the manifest of the machine, the
# per-frame CSV of every engine, the times of the whole pipeline and their summary. Run it from any
# directory after building; settings come from environment variables, e.g.
#   REPEATS=3 MEASURED=500 scripts/run_measurements.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD=${BUILD:-build}                    # build directory with pipeline (and pipeline_cuda)
FRAMES_DIR=${FRAMES_DIR:-data/gray}      # frames measured per engine, read into RAM first
VIDEO=${VIDEO:-data/film.mp4}            # input of the whole-pipeline runs
MEASURED=${MEASURED:-1000}               # measured frames per run, cycling through the input
WARMUP=${WARMUP:-100}                    # warm-up frames before them, kept in the CSV but marked
REPEATS=${REPEATS:-10}                   # runs of every configuration at maximum throughput
CAMERA_HZ=${CAMERA_HZ:-60}               # camera emulation rate
CAMERA_REPEATS=${CAMERA_REPEATS:-3}      # runs of the main configurations with the camera emulation
OUT=${OUT:-results/$(date +%Y%m%d-%H%M%S)}

# Everything the run needs is checked first, so that it does not fail after minutes of measuring.
[ -f "$BUILD/CMakeCache.txt" ] || { echo "no configured build in $BUILD" >&2; exit 1; }
grep -q '^PIPELINE_WITH_VIDEO:BOOL=ON' "$BUILD/CMakeCache.txt" ||
    { echo "the whole-pipeline runs need a build with PIPELINE_WITH_VIDEO=ON" >&2; exit 1; }
[ -f "$VIDEO" ] || { echo "no video $VIDEO" >&2; exit 1; }
[ -d "$FRAMES_DIR" ] || { echo "no frame directory $FRAMES_DIR" >&2; exit 1; }
# A run is never appended to an older one, whose rows the analysis would mix in.
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty" >&2; exit 1; }
has_cuda=0
grep -q '^PIPELINE_WITH_CUDA:BOOL=ON' "$BUILD/CMakeCache.txt" && has_cuda=1
mkdir -p "$OUT"
csv="$OUT/frames.csv"

# Numbers alone are not comparable without the machine and software that produced them.
cache() { grep -m1 "^$1:" "$BUILD/CMakeCache.txt" | cut -d= -f2- || true; }
{
    echo "date=$(date -Iseconds)"
    echo "commit=$(git rev-parse HEAD)$(git diff --quiet HEAD -- . ':!results' || echo -dirty)"
    echo "os=$(uname -srm)"
    echo "distribution=$( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") ||
                          sw_vers -productVersion 2>/dev/null || true)"
    echo "cpu=$( (grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs) ||
                 sysctl -n machdep.cpu.brand_string)"
    echo "cores=$(getconf _NPROCESSORS_ONLN)"
    echo "ram_gb=$(awk '/MemTotal/ {printf "%.1f", $2 / 1048576}' /proc/meminfo 2>/dev/null ||
                   sysctl -n hw.memsize | awk '{printf "%.1f", $1 / 1073741824}')"
    echo "gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null ||
                 echo none)"
    echo "cxx=$("$(cache CMAKE_CXX_COMPILER)" --version | head -1)"
    echo "nvcc=$(command -v nvcc > /dev/null && nvcc --version | tail -1 || echo none)"
    echo "mpi=$( (ompi_info --version 2>/dev/null || mpirun --version 2>/dev/null) |
                 grep -m1 -iE 'mpi.*[0-9]' || echo unknown)"
    echo "build_type=$(cache CMAKE_BUILD_TYPE)"
    echo "cxx_flags=$(cache CMAKE_CXX_FLAGS) $(cache CMAKE_CXX_FLAGS_RELEASE)"
    echo "cuda_flags=$(cache CMAKE_CUDA_FLAGS) $(cache CMAKE_CUDA_FLAGS_RELEASE)"
    echo "cuda_arch=$(cache PIPELINE_CUDA_ARCH)"
    echo "omp_threads=${OMP_NUM_THREADS:-default}"
    echo "frames_dir=$FRAMES_DIR measured=$MEASURED warmup=$WARMUP repeats=$REPEATS"
    echo "camera_hz=$CAMERA_HZ camera_repeats=$CAMERA_REPEATS"
    echo "queue_policy=no frame is dropped"
} > "$OUT/manifest.txt"

# One configuration per line: run name, then the program and its options.
configs=("seq $BUILD/pipeline --engine seq" "omp $BUILD/pipeline --engine omp")
camera=("seq $BUILD/pipeline --engine seq" "omp $BUILD/pipeline --engine omp")
if [ "$has_cuda" = 1 ]; then
    for v in R S F1 F2 F3; do configs+=("cuda-$v-s1 $BUILD/pipeline_cuda --variant $v --slots 1"); done
    for v in S F3; do
        for s in 2 3; do configs+=("cuda-$v-s$s $BUILD/pipeline_cuda --variant $v --slots $s"); done
    done
    camera+=("cuda-S-s1 $BUILD/pipeline_cuda --variant S --slots 1")
    camera+=("cuda-F3-s2 $BUILD/pipeline_cuda --variant F3 --slots 2")
fi

# Runs every configuration once per repeat, in a different random order each time, so that a slow
# phase of the machine does not always hit the same variant.
run_all() {
    local hz=$1 repeats=$2; shift 2
    for ((r = 1; r <= repeats; ++r)); do
        printf '%s\n' "$@" |
        awk -v r="$r" -v hz="$hz" 'BEGIN { srand(r * 7919 + hz) } { print rand() "\t" $0 }' |
        sort | cut -f2- |
        while read -r name program args; do
            echo "hz=$hz repeat $r/$repeats: $name"
            "$program" $args --input "$FRAMES_DIR" --csv "$csv" --frames "$MEASURED" --warmup "$WARMUP" \
                --hz "$hz" --run-id "$name-hz$hz-r$r" > /dev/null
        done
    done
}
run_all 0 "$REPEATS" "${configs[@]}"
run_all "$CAMERA_HZ" "$CAMERA_REPEATS" "${camera[@]}"

# The whole pipeline: decoding the video, the engine, the masks and the overlay video.
echo "engine,variant,run,frames,wall_s,fps" > "$OUT/pipeline.csv"
engines=("seq" "omp")
[ "$has_cuda" = 1 ] && engines+=("cuda")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for ((r = 1; r <= REPEATS; ++r)); do
    for engine in "${engines[@]}"; do
        variant=""; [ "$engine" = cuda ] && variant=S
        line=$("$BUILD/pipeline" --input "$VIDEO" --output "$tmp/masks" --overlay "$tmp/overlay.mp4" \
                   --engine "$engine" ${variant:+--variant $variant} | grep '^pipeline time')
        frames=$(ls "$tmp/masks" | wc -l | xargs)
        wall=$(echo "$line" | awk '{print $3}')
        fps=$(echo "$line" | awk '{print $5}')
        echo "$engine,$variant,$r,$frames,$wall,$fps" >> "$OUT/pipeline.csv"
        rm -rf "$tmp/masks" "$tmp/overlay.mp4"
    done
done

gzip -f "$csv"
python3 tools/analyze.py "$OUT"
