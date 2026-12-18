#!/usr/bin/env bash
# 1-Command Headline Benchmark Reproduction Script (`tools/repro_headline.sh`, Issue #574, #1145).
# Reproduces LeanSonic v3.5.0's headline Qwen4-35B-A3B NVFP4 Solo (~306 tok/s on RTX PRO 5000 72 GB;
# ~244 tok/s on RTX PRO 4500 32 GB; ~191 tok/s on RTX 5070 Ti 16 GB) and 16K Prefill using the bundled deterministic prompt fixture.
#
# Usage:
#   ./tools/repro_headline.sh <path/to/Qwen4-35B-A3B-NVFP4> [extra leansonic flags...]
#   # Example on 16 GB GPU / 32-64 GB Host RAM:
#   ./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4 --engram-ssd
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS="${1:-}"
if [[ -z "$WEIGHTS" || ! -d "$WEIGHTS" ]]; then
  echo "Usage: $0 <path/to/Qwen4-35B-A3B-NVFP4> [extra flags...]" >&2
  echo "Download weights first:" >&2
  echo "  hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4" >&2
  exit 1
fi
shift

BIN="${LEANSONIC_BIN:-$ROOT/target/release/leansonic}"
if [[ ! -x "$BIN" ]]; then
  echo "==> Building release binary ($BIN)..."
  (cd "$ROOT" && cargo build --release -p leansonic-cli)
fi

PROMPT_FILE="$ROOT/docs/benchmarks/fixtures/repro_headline_solo.txt"
PROMPT_SHA="$(sha256sum "$PROMPT_FILE" 2>/dev/null || shasum -a 256 "$PROMPT_FILE")"

echo "=== Environment Metadata ==="
echo "LeanSonic commit : $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Prompt fixture   : $PROMPT_FILE ($PROMPT_SHA)"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader 2>/dev/null || true
nvcc --version 2>/dev/null | grep -E "release" || true

echo ""
echo "=== 1. Headline Short Solo Decode (bundled fixture, --spec 0, --gen 256, --repeat 3) ==="
"$BIN" --kv nvfp4 "$@" bench --weights "$WEIGHTS" \
  --tokens "chat:@$PROMPT_FILE" --spec 0 --gen 256 --repeat 3

echo ""
echo "=== 2. Headline 16K Uncached Prefill (synth:16384, --spec 0, --gen 32, --repeat 2) ==="
"$BIN" --kv nvfp4 "$@" bench --weights "$WEIGHTS" \
  --tokens synth:16384 --spec 0 --gen 32 --repeat 2

echo ""
echo "=== Optional Basalt v0.8.0 Reference Build (commit bb70ebecd4) ==="
echo "  git clone https://github.com/jesdga95/basalt.git && cd basalt && git checkout bb70ebecd4"
echo "  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
