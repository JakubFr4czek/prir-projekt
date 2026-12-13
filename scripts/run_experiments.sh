#!/usr/bin/env bash
# Runs the experiments in stages, each of which answers one question, and leaves the raw CSV files
# and a manifest of every stage in results/<run>/<stage>/:
#   A  correctness: synthetic frames of odd sizes, every engine and tile, several thresholds
#   B  baseline: four resolutions of every scene; seq, OpenMP and every CUDA variant, one slot
#   C  stronger fusion: S, and F2 and F3 with every tile, at larger radii, at 1080p and 2160p
#   D  overlap: variant S with 1, 2 and 3 slots at maximum throughput and with a 30 and 60 Hz camera
#   E  MPI: a fixed batch of frames with 1 process up to one per physical core
#   F  whole program: a video file in, masks and an overlay video out, with the time of each phase
# Finally tools/hypotheses.py checks the hypotheses H1 to H5 on the results. The script needs the
# data of scripts/prepare_data.sh, a build with MPI and CUDA, and about 16 GB of RAM, because a
# measured 2160p run keeps all its masks for the validation after the clock stops. Paths are
# relative to the repository root; settings come from environment variables, e.g.
#   STAGES="B D" REPEATS=3 scripts/run_experiments.sh
# A stopped run is not resumed: start it again with a new OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/lib.sh

BUILD=${BUILD:-build}
DATA=${DATA:-data/experiments}       # made by scripts/prepare_data.sh
MEASURED=${MEASURED:-1000}           # measured frames per run, cycling through the input
WARMUP=${WARMUP:-100}                # warm-up frames before them, kept in the CSV but marked
REPEATS=${REPEATS:-5}                # runs of the main comparisons, in a random order
FEW_REPEATS=${FEW_REPEATS:-3}        # runs of the long or secondary configurations
MAIN_SCENE=${MAIN_SCENE:-crowd_run}  # the scene measured in every stage; the others run once
MPI_PROCESSES=${MPI_PROCESSES:-1 2 3 4 6}  # counts above the number of physical cores are skipped
STAGES=${STAGES:-A B C D E F}
OUT=${OUT:-results/$(date +%Y%m%d-%H%M%S)}

resolutions=(480p 720p 1080p 2160p)
tiles=(32x16 16x16 32x8 64x8)
thresholds=(0 50 100 200)  # 200 still finds edges in a 7x5 frame blurred with r=3

# Everything the run needs is checked first, so that it does not fail after an hour of measuring.
fail() { echo "$1" >&2; exit 1; }
for option in PIPELINE_WITH_OPENMP PIPELINE_WITH_CUDA PIPELINE_WITH_MPI PIPELINE_WITH_VIDEO; do
    grep -q "^$option:BOOL=ON" "$BUILD/CMakeCache.txt" 2>/dev/null ||
        fail "the experiments need a build in $BUILD with $option=ON"
done
[ -d "$DATA/$MAIN_SCENE" ] || fail "no data in $DATA; run scripts/prepare_data.sh first"
scenes=()
for dir in "$DATA"/*/; do
    scene=$(basename "$dir")
    [ "$scene" = sources ] || [ "$scene" = synthetic ] || scenes+=("$scene")
done
# A data set is complete only when its manifest exists, which prepare_data.sh writes last.
for scene in "${scenes[@]}"; do
    for res in "${resolutions[@]}"; do
        [ -f "$DATA/$scene/$res/gray/manifest.json" ] && [ -f "$DATA/$scene/$res/video.mp4" ] ||
            fail "$DATA/$scene/$res is not complete; run scripts/prepare_data.sh again"
    done
done
ls "$DATA"/synthetic/*/manifest.json > /dev/null 2>&1 || fail "no synthetic data in $DATA/synthetic"
[ "${#scenes[@]}" -ge 3 ] || echo "warning: only ${#scenes[@]} scenes (${scenes[*]}), three are expected" >&2
# A run is never appended to an older one, whose rows the analysis would mix in.
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || fail "$OUT is not empty"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)  # absolute, because ctest writes its report from the build directory
# One MPI process per physical core at most, because two processes on one core measure sharing.
cores=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
processes=()
for p in $MPI_PROCESSES; do
    if [ "$p" -le "$cores" ]; then processes+=("$p"); fi
done
check_processes=()  # the correctness stage splits frames between 2 and 4 processes
for p in 2 4; do
    if [ "$p" -le "$cores" ]; then check_processes+=("$p"); fi
done
# The results are tied to the exact frames by the checksums of the data sets.
grep -H '"sha256"' "$DATA"/*/*/gray/manifest.json "$DATA"/synthetic/*/manifest.json > "$OUT/data.txt"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Creates the directory of a stage with its manifest: the machine, then the settings given here.
begin_stage() {
    local dir=$OUT/$1; shift
    mkdir -p "$dir"
    write_machine_manifest "$dir/manifest.txt"
    { echo "measured=$MEASURED warmup=$WARMUP repeats=$REPEATS few_repeats=$FEW_REPEATS"
      echo "queue_policy=no frame is dropped"
      echo "data=checksums of the frames in ../data.txt"
      printf '%s\n' "$@"; } >> "$dir/manifest.txt"
    echo "== stage $(basename "$dir")"
}

# Prints the directory with the reference masks of a data set for the given filter settings. They
# are computed once by the sequential engine and kept next to the frames, so that every run only
# reads them; a directory that was not completed is never used.
reference() {
    local frames=$1 sigma=$2 radius=$3 threshold=$4
    local ref
    ref="$(dirname "$frames")/ref_s${sigma}_r${radius}_t${threshold}"
    if [ ! -d "$ref" ]; then
        rm -rf "$ref.part"
        # errexit does not work inside $(...), where this function runs, so failures return.
        "$BUILD/pipeline" --input "$frames" --output "$ref.part" --engine seq --sigma "$sigma" \
            --radius "$radius" --threshold "$threshold" > /dev/null || return 1
        mv "$ref.part" "$ref" || return 1
    fi
    echo "$ref"
}

repeats_of() { if [ "$1" = "$MAIN_SCENE" ]; then echo "$2"; else echo 1; fi; }

# Number of edge pixels in the masks of a directory, which shows that a comparison of masks is
# not a comparison of empty images.
count_edges() {
    python3 - "$1" <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from compare import read_pgm
print(sum(int((read_pgm(p) == 255).sum()) for p in Path(sys.argv[1]).glob("mask_*.pgm")))
EOF
}

stage_A() {
    begin_stage A "data=$DATA/synthetic" "thresholds=${thresholds[*]} sigma=1 radius=3" \
        "gpu_stages=the GPU keeps its intermediate images in device memory, so its masks are compared" \
        "at every threshold, here and on random images in tests/test_cuda.cpp"
    local dir=$OUT/A frames size t v tile engine p identical files same f
    local ctest=passed
    ctest --test-dir "$BUILD" --output-junit "$dir/ctest.xml" > "$dir/ctest.log" 2>&1 || ctest=FAILED
    echo "ctest=$ctest" >> "$dir/manifest.txt"
    echo "size,threshold,edge_pixels,processes,identical_masks" > "$dir/mpi.csv"
    echo "size,engine,stage_files,identical_files" > "$dir/stages.csv"
    for frames in "$DATA"/synthetic/*/; do
        size=$(basename "$frames")
        rm -rf "${tmp:?}"/*
        for t in "${thresholds[@]}"; do
            local configs=("seq-$size-t$t $BUILD/pipeline --engine seq --threshold $t"
                           "omp-$size-t$t $BUILD/pipeline --engine omp --threshold $t"
                           "cuda-S-s2-$size-t$t $BUILD/pipeline_cuda --variant S --slots 2 --threshold $t")
            for v in R S F1; do
                configs+=("cuda-$v-$size-t$t $BUILD/pipeline_cuda --variant $v --threshold $t")
            done
            for v in F2 F3; do
                for tile in "${tiles[@]}"; do
                    local tiled="$BUILD/pipeline_cuda --variant $v --tile $tile --threshold $t"
                    configs+=("cuda-$v-$tile-$size-t$t $tiled")
                done
            done
            # Every frame once (frames 0), no warm-up, at maximum rate, one run.
            run_configs "$frames" "$dir/frames.csv" 0 0 0 1 "${configs[@]}"

            # MPI saves masks only, which are compared file by file with those of the reference.
            "$BUILD/pipeline" --input "$frames" --output "$tmp/seq-t$t" --threshold "$t" > /dev/null
            local edges
            edges=$(count_edges "$tmp/seq-t$t")
            for p in "${check_processes[@]}"; do
                mpirun -n "$p" "$BUILD/pipeline_mpi" "$frames" "$tmp/mpi-$p-t$t" 1 3 "$t" \
                    < /dev/null > /dev/null
                if python3 tools/compare.py "$tmp/seq-t$t" "$tmp/mpi-$p-t$t" > /dev/null; then identical=yes
                else identical=no; fi
                echo "$size,$t,$edges,$p,$identical" >> "$dir/mpi.csv"
            done
        done

        # The CPU engines also save their blurred image and derivatives, which must be identical.
        for engine in seq omp; do
            "$BUILD/pipeline" --input "$frames" --output "$tmp/$engine" --engine "$engine" \
                --dump-stages "$tmp/$engine-stages" > /dev/null
        done
        files=$(find "$tmp/seq-stages" -type f | wc -l | xargs)
        same=0
        for f in "$tmp"/seq-stages/*; do
            if cmp -s "$f" "$tmp/omp-stages/$(basename "$f")"; then same=$((same + 1)); fi
        done
        echo "$size,omp,$files,$same" >> "$dir/stages.csv"
    done
    python3 tools/analyze.py "$dir" > /dev/null

    # The verdict of the stage, also printed, because a wrong mask makes the measurements pointless.
    local wrong_runs bad_mpi bad_stages verdict=passed
    wrong_runs=$(awk -F, 'NR == 1 { for (i = 1; i <= NF; ++i) col[$i] = i; next }
                          $col["wrong"] + $col["wrong_warmup"] > 0' "$dir/runs.csv" | wc -l | xargs)
    bad_mpi=$(grep -c ',no$' "$dir/mpi.csv" || true)
    bad_stages=$(awk -F, 'NR > 1 && $3 != $4' "$dir/stages.csv" | wc -l | xargs)
    if [ "$ctest" != passed ] || [ "$wrong_runs" != 0 ] || [ "$bad_mpi" != 0 ] || [ "$bad_stages" != 0 ]; then
        verdict=FAILED
    fi
    echo "verdict=$verdict (ctest $ctest, runs with wrong masks $wrong_runs, MPI mismatches $bad_mpi," \
         "CPU stage mismatches $bad_stages)" | tee -a "$dir/manifest.txt"
}

stage_B() {
    begin_stage B "scenes=${scenes[*]} main_scene=$MAIN_SCENE resolutions=${resolutions[*]}" \
        "sigma=1 radius=3 threshold=100 hz=0 slots=1 tile=32x16"
    local scene res frames ref v
    for scene in "${scenes[@]}"; do
        mkdir -p "$OUT/B/$scene"
        for res in "${resolutions[@]}"; do
            frames=$DATA/$scene/$res/gray
            ref=$(reference "$frames" 1 3 100)
            local configs=("seq-$res $BUILD/pipeline --engine seq --reference $ref"
                           "omp-$res $BUILD/pipeline --engine omp --reference $ref")
            for v in R S F1 F2 F3; do
                configs+=("cuda-$v-$res $BUILD/pipeline_cuda --variant $v --reference $ref")
            done
            run_configs "$frames" "$OUT/B/$scene/frames.csv" "$MEASURED" "$WARMUP" 0 \
                "$(repeats_of "$scene" "$REPEATS")" "${configs[@]}"
        done
        gzip -f "$OUT/B/$scene/frames.csv"
        python3 tools/analyze.py "$OUT/B/$scene" > /dev/null
    done
}

stage_C() {
    begin_stage C "scene=$MAIN_SCENE resolutions=1080p 2160p tiles=${tiles[*]}" \
        "sigma/radius=1/3 2/6 3/9 threshold=100 hz=0 slots=1"
    local res frames ref sigma radius setting v tile
    for res in 1080p 2160p; do
        frames=$DATA/$MAIN_SCENE/$res/gray
        for setting in "1 3" "2 6" "3 9"; do
            read -r sigma radius <<< "$setting"
            ref=$(reference "$frames" "$sigma" "$radius" 100)
            local filters="--sigma $sigma --radius $radius --reference $ref"
            local configs=("cuda-S-$res-r$radius $BUILD/pipeline_cuda --variant S $filters")
            for v in F2 F3; do
                for tile in "${tiles[@]}"; do
                    local tiled="$BUILD/pipeline_cuda --variant $v --tile $tile $filters"
                    configs+=("cuda-$v-$tile-$res-r$radius $tiled")
                done
            done
            run_configs "$frames" "$OUT/C/frames.csv" "$MEASURED" "$WARMUP" 0 "$FEW_REPEATS" "${configs[@]}"
        done
    done
    gzip -f "$OUT/C/frames.csv"
    python3 tools/analyze.py "$OUT/C" > /dev/null
}

stage_D() {
    begin_stage D "scene=$MAIN_SCENE resolutions=1080p 2160p variant=S slots=1 2 3" \
        "hz=0 ($REPEATS runs), 30 and 60 ($FEW_REPEATS runs)" "sigma=1 radius=3 threshold=100"
    local res frames ref hz s
    for res in 1080p 2160p; do
        frames=$DATA/$MAIN_SCENE/$res/gray
        ref=$(reference "$frames" 1 3 100)
        local configs=()
        for s in 1 2 3; do
            configs+=("cuda-S-s$s-$res $BUILD/pipeline_cuda --variant S --slots $s --reference $ref")
        done
        run_configs "$frames" "$OUT/D/frames.csv" "$MEASURED" "$WARMUP" 0 "$REPEATS" "${configs[@]}"
        for hz in 30 60; do
            run_configs "$frames" "$OUT/D/frames.csv" "$MEASURED" "$WARMUP" "$hz" "$FEW_REPEATS" \
                "${configs[@]}"
        done
    done
    gzip -f "$OUT/D/frames.csv"
    python3 tools/analyze.py "$OUT/D" > /dev/null
}

# The batch time comes from the program itself, which takes the slowest process via MPI_Reduce.
stage_E() {
    local frames=$DATA/$MAIN_SCENE/1080p/gray
    begin_stage E "scene=$MAIN_SCENE frames=$frames processes=${processes[*]} physical_cores=$cores" \
        "sigma=1 radius=3 threshold=100 binding=one process per core" \
        "batch_time=includes reading the PGM frames and writing the masks of every process"
    local ref line p r identical
    ref=$(reference "$frames" 1 3 100)
    echo "run,processes,nodes,frames,batch_s,fps,identical_masks" > "$OUT/E/mpi.csv"
    for ((r = 1; r <= REPEATS; ++r)); do
        for p in $(printf '%s\n' "${processes[@]}" | shuffled "mpi $r"); do
            echo "MPI repeat $r/$REPEATS: $p processes"
            rm -rf "$tmp/mpi"
            # The batch time includes reading the frames, so every run starts with them in the page
            # cache; otherwise the first run would also measure the disk.
            cat "$frames"/frame_*.pgm > /dev/null
            line=$(mpirun -n "$p" --bind-to core "$BUILD/pipeline_mpi" "$frames" "$tmp/mpi" 1 3 100 \
                       < /dev/null | grep '^frames ')
            identical=no
            if python3 tools/compare.py "$ref" "$tmp/mpi" > /dev/null; then identical=yes; fi
            # The line of pipeline_mpi reads: frames N, processes P, nodes K, batch time T s, F FPS
            echo "$line" | awk -v r="$r" -v same="$identical" -F'[ ,]+' \
                '{ print r "," $4 "," $6 "," $2 "," $9 "," $11 "," same }' >> "$OUT/E/mpi.csv"
        done
    done
}

# Each video has as many frames as its data set, so the start of the engine, e.g. creating the
# CUDA context on the first frame, is part of the time, as in a real start of the program. The
# overlay video of variant S at every scene and resolution stays in out/demo as the demonstration.
stage_F() {
    begin_stage F "scenes=${scenes[*]} main_scene=$MAIN_SCENE resolutions=${resolutions[*]}" \
        "input=video.mp4 (libx264), output=mask PGM files and an overlay video (libx264)" \
        "sigma=1 radius=3 threshold=100" "time=from opening the video to closing the overlay video"
    local csv=$OUT/F/pipeline.csv scene res r name engine variant out frames
    echo "scene,resolution,engine,variant,run,frames,wall_s,fps,decode_s,engine_s,masks_s,overlay_s" > "$csv"
    mkdir -p out/demo
    for scene in "${scenes[@]}"; do
        for ((r = 1; r <= $(repeats_of "$scene" "$FEW_REPEATS"); ++r)); do
            for res in "${resolutions[@]}"; do
                for name in $(printf '%s\n' seq omp cuda-R cuda-S cuda-F1 cuda-F2 cuda-F3 |
                              shuffled "$scene $res $r"); do
                    echo "pipeline $scene $res repeat $r: $name"
                    engine=${name%%-*}
                    variant=""
                    if [ "$engine" = cuda ]; then variant=${name#cuda-}; fi
                    rm -rf "$tmp/masks" "$tmp/overlay.mp4"
                    cat "$DATA/$scene/$res/video.mp4" > /dev/null  # in the page cache, as in stage E
                    out=$("$BUILD/pipeline" --input "$DATA/$scene/$res/video.mp4" --output "$tmp/masks" \
                              --overlay "$tmp/overlay.mp4" --engine "$engine" \
                              ${variant:+--variant "$variant"})
                    frames=$(find "$tmp/masks" -type f | wc -l | xargs)
                    # The lines of pipeline read: pipeline time T s, F FPS
                    # and: phase times decode a s, engine b s, masks c s, overlay d s
                    echo "$out" | awk -v pre="$scene,$res,$engine,$variant,$r,$frames" -F'[ ,]+' '
                        /^pipeline time/ { t = $3 "," $5 }
                        /^phase times/ { p = $4 "," $7 "," $10 "," $13 }
                        END { print pre "," t "," p }' >> "$csv"
                    if [ "$name" = cuda-S ]; then mv "$tmp/overlay.mp4" "out/demo/$scene-$res.mp4"; fi
                done
            done
        done
    done
}

for stage in $STAGES; do "stage_$stage"; done
python3 tools/hypotheses.py "$OUT"
