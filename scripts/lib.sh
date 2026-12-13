# Shell functions shared by the measurement scripts. Source it from the repository root.

# Value of a CMake cache entry of the build directory $BUILD.
cache() { grep -m1 "^$1:" "$BUILD/CMakeCache.txt" | cut -d= -f2- || true; }

# Writes the machine and build part of a run manifest to the file $1, because numbers are not
# comparable without the hardware and software that produced them. The caller appends the
# settings of its run.
write_machine_manifest() {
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
        echo "gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
                        2>/dev/null || echo none)"
        # The driver lowers the clocks of a GPU that is not fully busy, which changes kernel times
        # by several times, so the clocks at the start of the stage are recorded; locked clocks
        # (nvidia-smi -lgc) stay the same while idle.
        echo "gpu_state=$(nvidia-smi --query-gpu=pstate,clocks.sm,clocks.mem --format=csv,noheader \
                              2>/dev/null || echo none)"
        echo "cxx=$("$(cache CMAKE_CXX_COMPILER)" --version | head -1)"
        # The CUDA compiler of the build, which need not be on the PATH.
        local nvcc
        nvcc=$(cache CMAKE_CUDA_COMPILER)
        echo "nvcc=$([ -x "$nvcc" ] && "$nvcc" --version | tail -1 || echo none)"
        echo "mpi=$( (ompi_info --version 2>/dev/null || mpirun --version 2>/dev/null) |
                     grep -m1 -iE 'mpi.*[0-9]' || echo unknown)"
        echo "build_type=$(cache CMAKE_BUILD_TYPE)"
        echo "cxx_flags=$(cache CMAKE_CXX_FLAGS) $(cache CMAKE_CXX_FLAGS_RELEASE)"
        echo "cuda_flags=$(cache CMAKE_CUDA_FLAGS) $(cache CMAKE_CUDA_FLAGS_RELEASE)"
        echo "cuda_arch=$(cache PIPELINE_CUDA_ARCH)"
        echo "omp_threads=${OMP_NUM_THREADS:-default}"
    } > "$1"
}

# Prints the lines of stdin in a random order that depends only on the text $1, so that a run can
# be repeated in the same order. The text names the repeat and its context, e.g. the resolution,
# so that every context gets its own order.
shuffled() {
    local seed
    seed=$(printf '%s' "$1" | cksum | cut -d' ' -f1)
    awk -v seed="$seed" 'BEGIN { srand(seed % 2147483647) } { print rand() "\t" $0 }' | sort | cut -f2-
}

# Runs every configuration once per repeat, in a different random order each time, so that a slow
# phase of the machine does not always hit the same variant. A configuration is one string: a run
# name, the program and its options. The run id is <name>-hz<hz>-r<repeat>.
#   run_configs <input> <csv> <frames> <warmup> <hz> <repeats> <configuration>...
run_configs() {
    local input=$1 csv=$2 frames=$3 warmup=$4 hz=$5 repeats=$6; shift 6
    local r name program args
    for ((r = 1; r <= repeats; ++r)); do
        printf '%s\n' "$@" | shuffled "$input $csv $hz $r" |
        while read -r name program args; do
            echo "hz=$hz repeat $r/$repeats: $name"
            # $args holds several options, so it is split into words on purpose.
            # shellcheck disable=SC2086
            # stdin is the list of configurations, which a program reading it would consume.
            "$program" $args --input "$input" --csv "$csv" --frames "$frames" --warmup "$warmup" \
                --hz "$hz" --run-id "$name-hz$hz-r$r" < /dev/null > /dev/null
        done
    done
}
