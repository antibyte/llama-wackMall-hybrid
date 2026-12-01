#!/usr/bin/env bash
# Build Caveling-2-Mini on the Inkling GSQ-RCO IQ3_S file:
#   $HOME/models/caveling-2-mini/Caveling-2-Mini-GSQ-attn-IQ3_S-ud.gguf
#
# Caveling-2-Mini (caveman-so, Apache-2.0) is Inkling-2-Mini with only the 168 attention projection
# tensors post-trained (attn_q/k/v/output/gate/rel/sink_proj of the 24 physical layers); experts,
# router, loop gates and embeddings are byte-identical to the base. So the Inkling GSQ-RCO IQ3_S file
# this fork already runs (10.6 GiB, 56k context on the 6 GiB card) takes Caveling's attention:
#   1. download Caveling-2-Mini-Q4_K_M.gguf (attention BF16) and Caveling's imatrix
#   2. rewrite it into the inkling2 layout this fork loads (tools/gguf_inkling2_from_upstream.py)
#   3. llama-quantize the attention q/k/v/output/gate to the type the GSQ file uses for that tensor
#      (Q4_K..Q6_K, with Caveling's imatrix); attn_rel and attn_sink_proj stay BF16 as in GSQ
#   4. swap those 168 tensors into the GSQ file (tools/gguf_mix_experts.py)
# Needs the GSQ file (Inkling-2-Mini-GSQ-RCO-IQ3_S-ud.gguf), build-main-sm75 and a Python with numpy
# (CAVELING_PYTHON). The intermediate files are removed at the end.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DEST="${CAVELING_MODEL_DIR:-$HOME/models/caveling-2-mini}"
GSQ="${INKLING_GSQ:-$HOME/models/inkling-2-mini-gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S-ud.gguf}"
PYTHON="${CAVELING_PYTHON:-python3}"
QUANTIZE="${LLAMA_QUANTIZE:-$PROJECT_ROOT/build-main-sm75/bin/llama-quantize}"
BASE='https://huggingface.co/caveman-so/caveling-2-mini-GGUF/resolve/main'
OUT="$DEST/Caveling-2-Mini-GSQ-attn-IQ3_S-ud.gguf"
ATTN='^blk\.[0-9]+\.attn_(q|k|v|output|gate|rel|sink_proj)\.weight$'

[[ -f "$GSQ" ]] || { echo "missing $GSQ" >&2; exit 1; }
mkdir -p "$DEST"

download() {
    local name="$1"
    local expect="$2"
    local sha="$3"
    local out="$DEST/$name"
    if [[ -f "$out" ]] && [[ "$(stat -c%s "$out")" == "$expect" ]]; then
        echo "ok $out"
    else
        wget -c --retry-connrefused --tries=20 --timeout=60 --waitretry=5 \
            --progress=dot:giga -O "$out" "$BASE/$name?download=true"
        [[ "$(stat -c%s "$out")" == "$expect" ]] || { echo "size mismatch: $out" >&2; exit 1; }
    fi
    if [[ "${CAVELING_VERIFY:-1}" == 1 ]]; then
        echo "$sha  $out" | sha256sum -c -
    fi
}

download Caveling-2-Mini-Q4_K_M.gguf 18398579616 aab63d16dac44b32f57d53aa1982e9f18f130b88b992c10539f24feee87cd254
download imatrix.gguf 90752032 2c1fcde64556de9d2324798270c4b32ffcbc2f47e35cb0b8974b51971d4331fa

UD="$DEST/Caveling-2-Mini-Q4_K_M-ud.gguf"
ATTQ="$DEST/Caveling-2-Mini-attn-gsq-types-ud.gguf"
TYPES="$DEST/attn-types.txt"

"$PYTHON" "$PROJECT_ROOT/tools/gguf_inkling2_from_upstream.py" "$DEST/Caveling-2-Mini-Q4_K_M.gguf" "$UD.tmp"
mv "$UD.tmp" "$UD"

# per-tensor types of the GSQ file for the 168 attention tensors (BF16 ones stay BF16)
"$PYTHON" - "$GSQ" "$ATTN" "$PROJECT_ROOT/gguf-py" > "$TYPES" <<'PY'
import re, sys
sys.path.insert(0, sys.argv[3])
from gguf import GGUFReader
pat = re.compile(sys.argv[2])
n = 0
for t in GGUFReader(sys.argv[1]).tensors:
    if pat.search(t.name):
        print(f"^{re.escape(t.name)}$={t.tensor_type.name.lower()}")
        n += 1
if n != 168:
    sys.exit(f"expected 168 attention tensors in the GSQ file, found {n}")
PY

# everything else is requantized to Q4_K only to get a loadable file; those tensors are not used
"$QUANTIZE" --allow-requantize --imatrix "$DEST/imatrix.gguf" --tensor-type-file "$TYPES" \
    "$UD" "$ATTQ.tmp" Q4_K_M 8
mv "$ATTQ.tmp" "$ATTQ"

"$PYTHON" "$PROJECT_ROOT/tools/gguf_mix_experts.py" --base "$GSQ" --donor "$ATTQ" --pattern "$ATTN" --out "$OUT.tmp"
mv "$OUT.tmp" "$OUT"

if [[ "${CAVELING_KEEP:-0}" != 1 ]]; then
    rm -f "$UD" "$ATTQ"
fi
echo "model ready: $OUT"
