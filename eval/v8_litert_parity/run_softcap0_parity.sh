#!/usr/bin/env bash
# Build+run the CPU mock softcap=0 parity fixture (no GPU weights, no libLiteRt needed:
# the fixture's mock LiteRT provides the LiteRt* symbols). Sources resolved like build_shim.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
OUT="${1:-/tmp/mfa_parity_softcap0_build}"
REF="${MFAP_SRC_REF:-origin/vieenrose/prime8-mfa5-v8-guard}"
SRC="${MFAP_SRC_DIR:-}"
if [ -z "$SRC" ]; then
  if [ -f "$REPO/tools/litert_fused/mfa5_v8/mfa_engine.cc" ]; then SRC="$REPO/tools/litert_fused/mfa5_v8"
  else SRC="$OUT/src/tools/litert_fused/mfa5_v8"; rm -rf "$OUT/src"; mkdir -p "$OUT/src"; git -C "$REPO" archive "$REF" tools/litert_fused/mfa5_v8 | tar -x -C "$OUT/src"; fi
fi
mkdir -p "$OUT/obj"
CXXFLAGS="-O3 -march=native -std=c++17 -fPIC -fopenmp -ffp-contract=off -I$SRC -I$SRC/third_party -I$HERE"
for f in mfa_engine.cc mfa_guards.cc mfa_brief_v3.cc i8_attn.cc split_attn.cc mfa_capi_v3_shim.cc softcap0_parity_fixture.cc; do
  src="$SRC/$f"; [ -f "$src" ] || src="$HERE/$f"
  o="$OUT/obj/$(basename "$f" .cc).o"; echo "CXX $(basename "$f")"
  nice -n 19 c++ $CXXFLAGS -c "$src" -o "$o"
done
nice -n 19 c++ -fopenmp -o "$OUT/softcap0_parity_fixture" "$OUT"/obj/*.o -lpthread
"$OUT/softcap0_parity_fixture"
