#!/usr/bin/env bash
# ------------------------------------------------------------------------------
# Launch the bifurcation experiments on a compute server as independent
# Julia processes (1D: one per kernel exponent p; 2D: one per (p, δ)).
#
#   ./launch_server.sh            # 1D + 2D, server presets
#   ./launch_server.sh 1d         # only 1D
#   ./launch_server.sh 2d         # only 2D
#
# Environment knobs:
#   JULIA=julia  BLAS_THREADS=2  PRESET=server  EXTRA_ARGS="--dw 5"  DELTAS_2D="0 0.5 1"
# 3 (1D) + 9 (2D) processes × BLAS_THREADS cores.
# Logs: logs/<exp>_p<p>.log ; results: ../output/julia_bifurcation_{1,2}d/
# ------------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")"

JULIA=${JULIA:-julia}
BLAS_THREADS=${BLAS_THREADS:-2}
PRESET=${PRESET:-server}
EXTRA_ARGS=${EXTRA_ARGS:-}
WHAT=${1:-all}

export OPENBLAS_NUM_THREADS=$BLAS_THREADS
export OMP_NUM_THREADS=$BLAS_THREADS
export JULIA_NUM_THREADS=1

mkdir -p logs
"$JULIA" --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

run() {   # $1 = 1d|2d, $2 = p, further args passed on
  local dim=$1 p=$2; shift 2
  local log="logs/${dim}_p${p}$(echo "$*" | tr -d ' -').log"
  echo "starting $dim, p = $p $*  -> $log"
  nohup "$JULIA" --project=. "run-bifurcation-asym-$dim.jl" --preset "$PRESET" --p "$p" "$@" $EXTRA_ARGS \
        > "$log" 2>&1 &
}

# 1D: one process per p (all δ, d_w inside); 2D: one process per (p, δ)
for p in 1 2 4; do
  if [[ "$WHAT" == "all" || "$WHAT" == "1d" ]]; then run 1d "$p"; fi
  if [[ "$WHAT" == "all" || "$WHAT" == "2d" ]]; then
    for d in ${DELTAS_2D:-0 0.5 1}; do run 2d "$p" --delta "$d"; done
  fi
done
echo "running in background; follow with: tail -f logs/*.log"
