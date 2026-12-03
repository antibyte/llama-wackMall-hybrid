#!/usr/bin/env bash
# Fetch unsloth/flint-v1.1-GGUF UD-Q4_K_XL into $HOME/models/flint-v1.1 (Flint 1.1, 2026-12-02).
# Revision 3a53d35c54c9cc25c24d535df4d262e10ab04b33.
set -euo pipefail

DEST="${FLINT_MODEL_DIR:-$HOME/models/flint-v1.1}"
mkdir -p "$DEST"

out="$DEST/flint-v1.1-UD-Q4_K_XL.gguf"
expect=25105479424
url='https://huggingface.co/unsloth/flint-v1.1-GGUF/resolve/main/flint-v1.1-UD-Q4_K_XL.gguf?download=true'

if [[ -f "$out" ]] && [[ "$(stat -c%s "$out")" == "$expect" ]]; then
    echo "ok $out"
    exit 0
fi

# The Xet CDN stalls on this host. The resolve URL still resumes with wget.
export HF_HUB_DISABLE_XET=1

wget -c --retry-connrefused --tries=20 --timeout=60 --waitretry=5 \
    --progress=dot:giga -O "$out" "$url"
[[ "$(stat -c%s "$out")" == "$expect" ]] || {
    echo "size mismatch: $out" >&2
    exit 1
}
echo "model ready in $DEST"
