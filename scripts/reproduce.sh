#!/usr/bin/env bash
# Reproduces the results of the report with one command: prepares the data, runs the validation
# (stage A, which includes ctest), the measurement series (stages B to E) and the overlay
# demonstration (stage F, whose videos stay in out/demo), checks the hypotheses and makes the
# figures and tables of the report. It needs a configured build with MPI and CUDA, NumPy and matplotlib.
#   OWN_VIDEO=recording.mp4 scripts/reproduce.sh
set -euo pipefail
# The own recording may be given relative to the current directory, so it is resolved first.
if [ -n "${OWN_VIDEO:-}" ]; then OWN_VIDEO=$(realpath "$OWN_VIDEO"); export OWN_VIDEO; fi
cd "$(dirname "$0")/.."

# The GPU times depend on its clocks, which only an administrator can lock (see report/report.md).
echo "GPU state: $(nvidia-smi --query-gpu=pstate,clocks.sm,clocks.mem --format=csv,noheader 2>/dev/null ||
                   echo none)"

OUT=${OUT:-results/$(date +%Y%m%d-%H%M%S)}
export OUT
scripts/prepare_data.sh
scripts/run_experiments.sh
python3 tools/report.py "$OUT" report > "$OUT/tables.md"
echo "results in $OUT, figures in report/figures, tables in $OUT/tables.md"
