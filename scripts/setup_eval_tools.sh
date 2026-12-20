#!/usr/bin/env bash
# Setup evaluation-only tools: Fastchess + official historic Stockfish 8..12 (1-core ladder).
# NOTE: These binaries are STRICTLY for post-training evaluation — never used during training.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$(command -v g++-14 >/dev/null 2>&1 && echo g++-14 || echo g++)}"
JOBS="${JOBS:-$(nproc)}"

mkdir -p "$ROOT/third_party"

# 1. Build Fastchess (MIT License)
if [ ! -x "$ROOT/third_party/fastchess/fastchess" ]; then
  echo "=== Building Fastchess ==="
  git clone --depth 1 https://github.com/Disservin/fastchess.git "$ROOT/third_party/fastchess"
  make -C "$ROOT/third_party/fastchess" -j"$JOBS" CXX="$CXX"
fi

# 2. Build Official Historic Stockfish 8, 9, 10, 11, 12 (GPL-3.0)
mkdir -p "$ROOT/third_party/historic_sf"
if [ ! -d "$ROOT/third_party/historic_sf/repo" ]; then
  echo "=== Cloning Official Stockfish Repository ==="
  git clone --no-checkout https://github.com/official-stockfish/Stockfish.git "$ROOT/third_party/historic_sf/repo"
fi

for ver in sf_8 sf_9 sf_10 sf_11; do
  if [ ! -x "$ROOT/third_party/historic_sf/stockfish_${ver}" ]; then
    echo "=== Building Stockfish ${ver} (classical 1-core benchmark) ==="
    git -C "$ROOT/third_party/historic_sf/repo" checkout -f "$ver" >/dev/null 2>&1
    make -C "$ROOT/third_party/historic_sf/repo/src" clean >/dev/null 2>&1
    make -C "$ROOT/third_party/historic_sf/repo/src" -j"$JOBS" build ARCH=x86-64-bmi2 COMP=gcc CXX="$CXX" >/dev/null 2>&1 || \
    make -C "$ROOT/third_party/historic_sf/repo/src" -j"$JOBS" build ARCH=x86-64-modern COMP=gcc CXX="$CXX" >/dev/null 2>&1
    cp "$ROOT/third_party/historic_sf/repo/src/stockfish" "$ROOT/third_party/historic_sf/stockfish_${ver}"
    chmod +x "$ROOT/third_party/historic_sf/stockfish_${ver}"
  fi
done

if [ ! -x "$ROOT/third_party/historic_sf/stockfish_sf_12" ]; then
  echo "=== Building Stockfish 12 (first NNUE release) ==="
  NNUE_FILE="$ROOT/third_party/historic_sf/nn-82215d0fd0df.nnue"
  if [ ! -f "$NNUE_FILE" ]; then
    curl -fL "https://tests.stockfishchess.org/api/nn/nn-82215d0fd0df.nnue" -o "$NNUE_FILE"
  fi
  git -C "$ROOT/third_party/historic_sf/repo" checkout -f sf_12 >/dev/null 2>&1
  cp "$NNUE_FILE" "$ROOT/third_party/historic_sf/repo/src/"
  make -C "$ROOT/third_party/historic_sf/repo/src" clean >/dev/null 2>&1
  make -C "$ROOT/third_party/historic_sf/repo/src" -j"$JOBS" build ARCH=x86-64-avx2 COMP=gcc CXX="$CXX" >/dev/null 2>&1
  cp "$ROOT/third_party/historic_sf/repo/src/stockfish" "$ROOT/third_party/historic_sf/stockfish_sf_12"
  chmod +x "$ROOT/third_party/historic_sf/stockfish_sf_12"
fi

echo "=== All evaluation tools ready in third_party/ ==="
ls -lh "$ROOT/third_party/fastchess/fastchess" "$ROOT/third_party/historic_sf/stockfish_"*
