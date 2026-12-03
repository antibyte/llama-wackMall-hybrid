#!/usr/bin/env bash
# Fetch Swift Inkling 2 Mini GSQ-RCO IQ3_S (ukisai/Swift-Inkling-2-GSQ-RCO-GGUF, Apache-2.0) and rewrite it
# into the inkling2 layout this fork loads:
#   $HOME/models/swift-inkling-2-mini/Swift-Inkling-2-GSQ-RCO-IQ3_S-ud.gguf
#
# Swift (UkisAI) is Inkling-2-Mini post-trained for shorter reasoning: only attention q/k/v/o of the
# 24 physical layers and output.weight differ from the base (97 tensors). UkisAI quantized them with the
# ISTA-DASLab GSQ-RCO allocation and copied the other 607 tensors byte for byte from ISTA's IQ3_S file,
# the file inkling-2-mini runs. So the result has Inkling's size, types, context and speed.
#   1. download Swift-Inkling-2-GSQ-RCO-IQ3_S.gguf (upstream inkling2_loop layout), check size and SHA256
#   2. tools/gguf_inkling2_from_upstream.py (metadata and loop tensors only, weights unchanged)
#   3. if the Inkling GSQ file is there: check that tensor names and types match and that exactly the
#      97 Swift tensors differ from it
# Needs a Python with numpy (SWIFT_PYTHON). The upstream-layout download is removed unless SWIFT_KEEP=1.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DEST="${SWIFT_MODEL_DIR:-$HOME/models/swift-inkling-2-mini}"
GSQ="${INKLING_GSQ:-$HOME/models/inkling-2-mini-gsq/Inkling-2-Mini-GSQ-RCO-IQ3_S-ud.gguf}"
PYTHON="${SWIFT_PYTHON:-python3}"
# revision 18f6d0acf40fe8c1e69e5f3e42d7c8d9b52834dc
BASE='https://huggingface.co/ukisai/Swift-Inkling-2-GSQ-RCO-GGUF/resolve/main'
NAME=Swift-Inkling-2-GSQ-RCO-IQ3_S.gguf
EXPECT=11425259488
SHA=f672baac5eda6d91ebf83b10381fc1ad8af0e5e89c16209d49c82d347dc19f83
IN="$DEST/$NAME"
OUT="$DEST/${NAME%.gguf}-ud.gguf"

mkdir -p "$DEST"
if [[ -f "$OUT" ]] && [[ ! -f "$IN" ]]; then
    echo "model ready: $OUT"
    exit 0
fi

if [[ -f "$IN" ]] && [[ "$(stat -c%s "$IN")" == "$EXPECT" ]]; then
    echo "ok $IN"
else
    wget -c --retry-connrefused --tries=20 --timeout=60 --waitretry=5 \
        --progress=dot:giga -O "$IN" "$BASE/$NAME?download=true"
    [[ "$(stat -c%s "$IN")" == "$EXPECT" ]] || { echo "size mismatch: $IN" >&2; exit 1; }
fi
if [[ "${SWIFT_VERIFY:-1}" == 1 ]]; then
    echo "$SHA  $IN" | sha256sum -c -
fi

"$PYTHON" "$PROJECT_ROOT/tools/gguf_inkling2_from_upstream.py" "$IN" "$OUT.tmp"

if [[ -f "$GSQ" ]]; then
    "$PYTHON" - "$OUT.tmp" "$GSQ" "$PROJECT_ROOT/gguf-py" <<'PY'
import re, sys
import numpy as np
sys.path.insert(0, sys.argv[3])
from gguf import GGUFReader
swift = {t.name: t for t in GGUFReader(sys.argv[1]).tensors}
base = {t.name: t for t in GGUFReader(sys.argv[2]).tensors}
if swift.keys() != base.keys():
    sys.exit(f"tensor names differ: {sorted(swift.keys() ^ base.keys())[:8]}")
changed = re.compile(r"^(blk\.[0-9]+\.attn_(q|k|v|output)\.weight|output\.weight)$")
diff, bad = [], []
for name, t in swift.items():
    b = base[name]
    if t.tensor_type != b.tensor_type or list(t.shape) != list(b.shape):
        bad.append(f"{name}: {t.tensor_type.name} {list(t.shape)} vs {b.tensor_type.name} {list(b.shape)}")
    elif not np.array_equal(t.data.view(np.uint8), b.data.view(np.uint8)):
        diff.append(name)
if bad:
    sys.exit("types differ: " + "; ".join(bad[:8]))
outside = [n for n in diff if not changed.match(n)]
expected = [n for n in swift if changed.match(n)]
if outside or len(diff) != len(expected) or len(expected) != 97:
    sys.exit(f"expected the 97 Swift tensors to differ, got {len(diff)} ({len(outside)} outside the set: {outside[:8]})")
print(f"checked: {len(swift)} tensors, types equal, the 97 Swift tensors differ, {len(swift) - 97} bit-equal to {sys.argv[2]}")
PY
fi
mv "$OUT.tmp" "$OUT"

if [[ "${SWIFT_KEEP:-0}" != 1 ]]; then
    rm -f "$IN"
fi
echo "model ready: $OUT"
