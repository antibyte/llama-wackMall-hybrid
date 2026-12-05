#!/usr/bin/env bash
# Fetch Qwen4-35B-A3B UD-Q4_K_M (unsloth/Qwen4-35B-A3B-GGUF) for agollm's qwen4-35b-a3b recipe:
#   $HOME/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf
# The first file holds the weights including the MTP layer (blk.40); the second only the per-layer n-gram
# table (per_layer_token_embd, 11.5 GB IQ4_NL), which llama-server mmaps from disk.
#
# The arch (qwen4exp) is ported into this fork (src/models/qwen4exp.cpp); the recipe runs build-main-sm75.
# The upstream reference build used for the KLD and speed comparison (ggml-org llama.cpp master, with
# ~/src/llama.cpp cloned from ggml-org):
#   git -C ~/src/llama.cpp worktree add --detach ~/src/llama.cpp-qwen4 df636cd87
#   cd ~/src/llama.cpp-qwen4 && cmake -B build-sm75 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
#       -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
#   cmake --build build-sm75 -j 12 --target llama-server llama-bench
#
# Downloads use aria2c (8 connections, resumes) when it is installed, else wget. hf download stalled
# repeatedly on this repo (Xet and plain HTTP). Each file is checked for size and SHA256 (QWEN4_VERIFY=0 skips
# the hash).
set -euo pipefail

DEST="${QWEN4_MODEL_DIR:-$HOME/models/qwen4-35b-a3b}/UD-Q4_K_M"
REV=85a51187d937d87d799be9a10fa30732ee31432c
BASE_URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV/UD-Q4_K_M"
FILES=(
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf 23664328800 e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76"
    "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf 11520258240 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
)

mkdir -p "$DEST"
for entry in "${FILES[@]}"; do
    read -r name size sha <<<"$entry"
    out="$DEST/$name"
    if [[ -f "$out" ]] && [[ "$(stat -c%s "$out")" == "$size" ]] && [[ ! -f "$out.aria2" ]]; then
        echo "ok $out"
    elif command -v aria2c >/dev/null; then
        # one URL per call: aria2c treats several URLs on one command line as mirrors of one file
        aria2c -x 8 -s 8 -c --max-tries=0 --retry-wait=5 --timeout=30 --summary-interval=0 \
            --console-log-level=warn -d "$DEST" -o "$name" "$BASE_URL/$name?download=true"
    else
        wget -c --retry-connrefused --tries=20 --timeout=60 --waitretry=5 \
            --progress=dot:giga -O "$out" "$BASE_URL/$name?download=true"
    fi
    [[ "$(stat -c%s "$out")" == "$size" ]] || { echo "size mismatch: $out" >&2; exit 1; }
    if [[ "${QWEN4_VERIFY:-1}" == 1 ]]; then
        echo "$sha  $out" | sha256sum -c -
    fi
done
echo "model ready: $DEST/${FILES[0]%% *}"
