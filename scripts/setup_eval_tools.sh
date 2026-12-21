#!/usr/bin/env bash
# Setup evaluation-only tools: Fastchess + official historic Stockfish 8..15 (1-core ladder).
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

# 2. Build Official Historic Stockfish 8, 9, 10, 11, 12, 13, 14, 15 (GPL-3.0)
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

build_sf_nnue() {
  local ver="$1"
  local nnue="$2"
  local arch="${3:-x86-64-avx2}"
  if [ ! -x "$ROOT/third_party/historic_sf/stockfish_${ver}" ]; then
    echo "=== Building Stockfish ${ver} (NNUE: ${nnue}) ==="
    local nnue_file="$ROOT/third_party/historic_sf/${nnue}"
    if [ ! -f "$nnue_file" ]; then
      curl -fL "https://tests.stockfishchess.org/api/nn/${nnue}" -o "$nnue_file"
    fi
    git -C "$ROOT/third_party/historic_sf/repo" checkout -f "$ver" >/dev/null 2>&1
    cp "$nnue_file" "$ROOT/third_party/historic_sf/repo/src/"
    make -C "$ROOT/third_party/historic_sf/repo/src" clean >/dev/null 2>&1
    make -C "$ROOT/third_party/historic_sf/repo/src" -j"$JOBS" build ARCH="$arch" COMP=gcc CXX="$CXX" >/dev/null 2>&1 || \
    make -C "$ROOT/third_party/historic_sf/repo/src" -j"$JOBS" build ARCH=x86-64-avx2 COMP=gcc CXX="$CXX" >/dev/null 2>&1
    cp "$ROOT/third_party/historic_sf/repo/src/stockfish" "$ROOT/third_party/historic_sf/stockfish_${ver}"
    chmod +x "$ROOT/third_party/historic_sf/stockfish_${ver}"
  fi
}

build_sf_nnue sf_12 nn-82215d0fd0df.nnue x86-64-avx2
build_sf_nnue sf_13 nn-62ef826d1a6d.nnue x86-64-avx512
build_sf_nnue sf_14 nn-3475407dc199.nnue x86-64-avx512
build_sf_nnue sf_15 nn-6877cd24400e.nnue x86-64-avx512

echo "=== All evaluation tools ready in third_party/ ==="
ls -lh "$ROOT/third_party/fastchess/fastchess" "$ROOT/third_party/historic_sf/stockfish_"*
