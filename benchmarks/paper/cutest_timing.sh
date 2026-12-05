#!/bin/bash
# The timing run of the CUTEst time columns: the (problem, configuration) rows of <tasks.csv>
# (benchmarks/instances/cutest_timing.csv), all seven configurations in one pool of CPU_NW workers (default 30),
# interleaved problem by problem (--order=problem), every worker first solving the warm-up problems with every
# configuration, Ipopt's factorizations counted through <libhslcount.so> (benchmarks/hslcount/build.sh), the settings of
# the CPU suite (tol 1e-8, cvtol 1e-4, max_iter 3000, 3600 s cap), under the stall watchdog (7200 s). The compilation time
# spent in each task goes to compile__<config>__ma57.csv; the 1-minute load average is logged every 5 minutes in
# <outdir>/loadavg.log.
#
#   benchmarks/paper/cutest_timing.sh <tasks.csv> <outdir> <libhslcount.so>
#   python3 benchmarks/paper/cutest_timing.py <tasks.csv> <outdir> <dest>       (checks; the CSVs with the new times)
set -u
PUB=$(cd "$(dirname "$0")/../.." && pwd)
TASKS=$(realpath "$1"); OUT=$(realpath -m "$2"); SHIM=$(realpath "$3")
NW=${CPU_NW:-30}
mkdir -p "$OUT/rows"
LOAD=$OUT/loadavg.log
echo "$(date -Is) START head=$(git -C "$PUB" rev-parse --short HEAD) workers=$NW loadavg $(cat /proc/loadavg)" >> "$LOAD"
( while sleep 300; do echo "$(date -Is) loadavg1 $(cut -d' ' -f1 /proc/loadavg)"; done ) >> "$LOAD" &
LP=$!
trap 'pkill -P $LP 2>/dev/null; kill $LP 2>/dev/null' EXIT
CUDA_VISIBLE_DEVICES="" IPOPT_NFACT_SHIM=$SHIM PAPER_POOL_TAG=cutest_timing \
    "$PUB/benchmarks/paper/watch.sh" "$OUT/rows" "$OUT/rows/KILLED_AT" 7200 "$OUT/cutest_timing.log" -- \
    "$PUB/benchmarks/paper/julia.sh" "$PUB/benchmarks/envs/cpu" "$PUB/benchmarks/cutest.jl" \
    "$PUB/benchmarks/instances/cutest1060.txt" W,U6A,S,SP,liftedkkt,madnlp,ipopt ma57 "$NW" 3600 "$OUT" \
    --tasks="$TASKS" --order=problem --compile-times --trace
rc=$?
# Distributed workers left behind by a killed attempt (this run's tag only)
for p in $(pgrep -u "$(id -u)" julia); do
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "PAPER_POOL_TAG=cutest_timing" && kill -9 "$p" 2>/dev/null
done
echo "$(date -Is) END rc=$rc loadavg $(cat /proc/loadavg)" >> "$LOAD"
exit $rc
