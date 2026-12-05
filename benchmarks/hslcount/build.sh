#!/bin/bash
# Build libhslcount.so (see hslcount.c) against the HSL library of the CPU environment:
#   benchmarks/hslcount/build.sh [<outdir>]        (default benchmarks/out/hslcount)
# Prints the library path; pass it to the CUTEst driver as IPOPT_NFACT_SHIM=<path>.
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUTDIR=${1:-$ROOT/benchmarks/out/hslcount}
HSL=$("$ROOT/benchmarks/paper/julia.sh" "$ROOT/benchmarks/envs/cpu" --startup-file=no -e 'using HSL_jll; print(realpath(HSL_jll.libhsl_path))')
[ -f "$HSL" ] || { echo "build.sh: no libhsl.so at $HSL" >&2; exit 1; }
mkdir -p "$OUTDIR"
gcc -O2 -fPIC -shared -fvisibility=hidden -Wall -Wextra -DHSLCOUNT_REAL="\"$HSL\"" \
    -o "$OUTDIR/libhslcount.so" "$HERE/hslcount.c" \
    -L"$(dirname "$HSL")" -Wl,--no-as-needed -l:"$(basename "$HSL")" -Wl,--as-needed -Wl,-rpath,"$(dirname "$HSL")" \
    -Wl,--version-script="$HERE/hslcount.map" -ldl
echo "$OUTDIR/libhslcount.so"
