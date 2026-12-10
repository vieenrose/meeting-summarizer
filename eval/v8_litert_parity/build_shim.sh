#!/usr/bin/env bash
# Build libmfa_parity.so = unmodified mfa5_v8 sources (PR #10) + mfa_capi_v3_shim.cc, out of tree, -j2.
#   build_shim.sh [--src DIR] [--ref GITREF] [--out DIR] [--litert-lib FILE] [--jobs N]
# Source resolution: --src > <repo>/tools/litert_fused/mfa5_v8 (once PR #10 is merged) > `git archive` of --ref.
# Never writes into the repo tree; never touches ports or GPUs. CPU: nice -n 19, 2 compile jobs max.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
OUT=/media/big-disk-2/bolt/tmp/v8_litert_parity_build
REF=origin/vieenrose/prime8-mfa5-v8-guard
SRC=""
JOBS=2
LITERT_LIB=${LITERT_LIB:-/home/luigi/.venvs/litertlm/lib/python3.12/site-packages/litert_lm/liblitert-lm.so}
while [ $# -gt 0 ]; do
  case "$1" in
    --src) SRC="$2"; shift 2;; --ref) REF="$2"; shift 2;; --out) OUT="$2"; shift 2;;
    --litert-lib) LITERT_LIB="$2"; shift 2;; --jobs) JOBS="$2"; shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[ "$JOBS" -le 2 ] || { echo "refusing -j$JOBS: harness cap is -j2" >&2; exit 2; }
if [ -z "$SRC" ]; then
  if [ -f "$REPO/tools/litert_fused/mfa5_v8/mfa_engine.cc" ]; then
    SRC="$REPO/tools/litert_fused/mfa5_v8"
  else
    SRC="$OUT/src/tools/litert_fused/mfa5_v8"
    rm -rf "$OUT/src"; mkdir -p "$OUT/src"
    git -C "$REPO" archive "$REF" tools/litert_fused/mfa5_v8 | tar -x -C "$OUT/src"
  fi
fi
for f in mfa_engine.cc mfa_guards.cc mfa_brief_v3.cc i8_attn.cc split_attn.cc mfa_engine.h mfa_guards.h; do
  [ -f "$SRC/$f" ] || { echo "missing $SRC/$f (is PR #10 / mfa5_v8 v3 guard present?)" >&2; exit 1; }
done
grep -q make_brief500_v3_config "$SRC/mfa_guards.h" || { echo "$SRC lacks make_brief500_v3_config (need PR #10)" >&2; exit 1; }
mkdir -p "$OUT/obj"
[ -f "$LITERT_LIB" ] || { echo "LITERT_LIB not found: $LITERT_LIB (pass --litert-lib FILE)" >&2; exit 1; }
CXXFLAGS="-O3 -march=native -std=c++17 -fPIC -fopenmp -ffp-contract=off -I$SRC -I$SRC/third_party -I$HERE"
SRCS=("$SRC/mfa_engine.cc" "$SRC/mfa_guards.cc" "$SRC/mfa_brief_v3.cc" "$SRC/i8_attn.cc" "$SRC/split_attn.cc" "$HERE/mfa_capi_v3_shim.cc")
printf '%s\n' "${SRCS[@]}" | nice -n 19 xargs -P"$JOBS" -I{} sh -c 'o="'"$OUT"'/obj/$(basename {} .cc).o"; echo "CXX $(basename {})"; c++ '"$CXXFLAGS"' -c {} -o "$o"'
nice -n 19 c++ -shared -fopenmp -o "$OUT/libmfa_parity.so" "$OUT"/obj/*.o "$LITERT_LIB" -Wl,-rpath,"$(dirname "$LITERT_LIB")" -lpthread
echo "built $OUT/libmfa_parity.so (src=$SRC)"
nm -D --defined-only "$OUT/libmfa_parity.so" | grep -c ' T mfap_' | sed 's/^/mfap_ exports: /'
