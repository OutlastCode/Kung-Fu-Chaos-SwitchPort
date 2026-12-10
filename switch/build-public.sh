#!/usr/bin/env bash
# Build and audit the game-code-free Nintendo Switch public NRO (0.6.3).
# Requires zero retail disc files or generated C.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${1:-$ROOT/build-nx-public}"
OUT_ZIP="${2:-$BUILD_DIR/kfc-switch-0.6.3-public-install.zip}"

: "${DEVKITPRO:=/opt/devkitpro}"
export PATH="/opt/homebrew/bin:$DEVKITPRO/tools/bin:$DEVKITPRO/devkitA64/bin:$PATH"

echo "[build-public] Configuring game-code-free Switch build in $BUILD_DIR..."
cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/Switch.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DKFC_PUBLIC_NRO=ON \
  -DKFC_NX_GPU_DEFAULT=ON

echo "[build-public] Building kfc_recomp_nro..."
cmake --build "$BUILD_DIR" --target kfc_recomp_nro

ELF="$BUILD_DIR/kfc_recomp.elf"
NRO="$BUILD_DIR/kfc_recomp.nro"
MAP="$BUILD_DIR/kfc_recomp.map"

echo "[build-public] Auditing ELF symbols and linker map for zero game code (fail-closed)..."
command -v aarch64-none-elf-nm >/dev/null 2>&1 || { echo "ERROR: aarch64-none-elf-nm not found" >&2; exit 1; }
[ -s "$ELF" ] || { echo "ERROR: ELF missing or empty: $ELF" >&2; exit 1; }
[ -s "$NRO" ] || { echo "ERROR: NRO missing or empty: $NRO" >&2; exit 1; }
[ -s "$MAP" ] || { echo "ERROR: linker map missing or empty: $MAP" >&2; exit 1; }

NM_OUT="$(aarch64-none-elf-nm "$ELF")"
[ -n "$NM_OUT" ] || { echo "ERROR: nm produced empty symbol output" >&2; exit 1; }

GAME_SYMS="$(printf '%s\n' "$NM_OUT" | grep -cE " (sub_[0-9A-Fa-f]{6,}|recomp_dispatch_table)$" || true)"
GEN_OBJS="$(grep -cE "(gen_[0-9]+|recomp_[0-9]+|recomp_gen|recomp_dispatch)\.o\b" "$MAP" || true)"
if [ "$GAME_SYMS" != "0" ] || [ "$GEN_OBJS" != "0" ]; then
    echo "ERROR: Audit failed (game_syms=$GAME_SYMS, gen_objs=$GEN_OBJS)" >&2
    exit 1
fi
echo "[build-public] Audit PASS: 0 lifted game symbols, 0 generated C objects."

echo "[build-public] Packaging install ZIP -> $OUT_ZIP..."
python3 "$ROOT/tools/package-install.py" --version 0.6.3 "$NRO" "$OUT_ZIP"

shasum -a 256 "$NRO" "$OUT_ZIP"
ls -lh "$NRO" "$OUT_ZIP"
