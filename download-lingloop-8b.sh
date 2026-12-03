#!/usr/bin/env bash
# Fetch WebBrain-LingLoop-8B-A1.3B Q4_K_M (webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF) and rewrite it into the
# bailingmoe3 loop layout this fork loads:
#   $HOME/models/lingloop-8b/LingLoop-8B-A1.3B-Ling-Q4_K_M-outq4k-fork.gguf
#
# LingLoop is Ling-3.0-tiny with its core layers 4..19 run twice; a 12.63M-parameter FP32 adapter (depth-attention
# readers and rank-64 gates) lets the second pass read the first. The base weights were frozen during training, so
# the script puts the adapter on the Ling-3.0-tiny file agollm already runs (Q4_K_M with a Q4_K output head) instead
# of WebBrain's own quantization (F32 output head, 0.7 GB larger, slower decode):
#   1. download WebBrain-LingLoop-8B-A1.3B-Q4_K_M.gguf (pinned revision), check size and SHA256
#   2. tools/gguf_bailingmoe3_loop.py --base the Ling-3.0-tiny file: checks that names and shapes match and that the
#      F32 base tensors (routers, norms, biases) agree, then writes one block per layer visit
# LINGLOOP_BASE= (empty) converts WebBrain's own weights instead. Needs a Python with numpy (LINGLOOP_PYTHON).
# The downloaded file is removed unless LINGLOOP_KEEP=1.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DEST="${LINGLOOP_MODEL_DIR:-$HOME/models/lingloop-8b}"
BASE_FILE="${LINGLOOP_BASE-$HOME/models/ling-3.0-tiny/Ling-3.0-tiny-Q4_K_M-outq4k.gguf}"
PYTHON="${LINGLOOP_PYTHON:-python3}"
REV=3783a00f28d61b0130b40546727e1e60214ae988
BASE_URL="https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF/resolve/$REV"
NAME=WebBrain-LingLoop-8B-A1.3B-Q4_K_M.gguf
EXPECT=5615963232
SHA=787d1f1f966efbc893e46bfc809a68b821ff9c77a4ebbf24acac62f82fc363ad
IN="$DEST/$NAME"
if [[ -n "$BASE_FILE" ]]; then
    OUT="$DEST/LingLoop-8B-A1.3B-Ling-Q4_K_M-outq4k-fork.gguf"
else
    OUT="$DEST/${NAME%.gguf}-fork.gguf"
fi

mkdir -p "$DEST"
if [[ -f "$OUT" ]] && [[ ! -f "$IN" ]]; then
    echo "model ready: $OUT"
    exit 0
fi

if [[ -f "$IN" ]] && [[ "$(stat -c%s "$IN")" == "$EXPECT" ]]; then
    echo "ok $IN"
else
    wget -c --retry-connrefused --tries=20 --timeout=60 --waitretry=5 \
        --progress=dot:giga -O "$IN" "$BASE_URL/$NAME?download=true"
    [[ "$(stat -c%s "$IN")" == "$EXPECT" ]] || { echo "size mismatch: $IN" >&2; exit 1; }
fi
if [[ "${LINGLOOP_VERIFY:-1}" == 1 ]]; then
    echo "$SHA  $IN" | sha256sum -c -
fi

if [[ -n "$BASE_FILE" ]]; then
    [[ -f "$BASE_FILE" ]] || { echo "missing base $BASE_FILE (LINGLOOP_BASE= converts WebBrain's own weights)" >&2; exit 1; }
    "$PYTHON" "$PROJECT_ROOT/tools/gguf_bailingmoe3_loop.py" "$IN" "$OUT.tmp" --base "$BASE_FILE"
else
    "$PYTHON" "$PROJECT_ROOT/tools/gguf_bailingmoe3_loop.py" "$IN" "$OUT.tmp"
fi
mv "$OUT.tmp" "$OUT"

if [[ "${LINGLOOP_KEEP:-0}" != 1 ]]; then
    rm -f "$IN"
fi
echo "model ready: $OUT"
