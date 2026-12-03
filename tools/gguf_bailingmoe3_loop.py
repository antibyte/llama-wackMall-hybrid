#!/usr/bin/env python3
"""Rewrite a looped Ling-3.0 GGUF (arch bailingmoe3_loop, WebBrain-LingLoop, one
block per physical layer) into the layout this fork loads: arch bailingmoe3 with
one block per layer visit, as for inkling2. The visits of a core layer share its
weights; only metadata and the loop tensors change.

- block_count and attention.head_count_kv cover the visits: the layers before
  the loop, the loop layers loop.count times, the layers after it.
- loop.start/end/count -> loop.core_start/core_end and num_loops.
- blk.N.loop_{attn,ffn}_ctrl_{down,gain,forget} -> blk.N.loop_{attn,mlp}_*.
- the per-layer loop_msg_query (2 rows: attention, FFN) -> the global
  loop_res_query, rows [attn 0, ffn 0, attn 1, ffn 1, ...] of the core layers.

--base BASE.gguf takes every non-loop tensor from a plain bailingmoe3 GGUF of
the same base model (another quantization of Ling-3.0-tiny), so the loop runs
on weights whose quality and speed are known. The loop adapter was trained with
the base frozen: names and shapes must match, and every tensor stored as F32 in
both files (routers, norms, biases) must agree within --tol.

Usage: gguf_bailingmoe3_loop.py IN.gguf OUT.gguf [--base BASE.gguf] [--tol 1e-6]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

OLD, NEW = "bailingmoe3_loop.", "bailingmoe3."
RENAME = {"loop.start": "loop.core_start", "loop.end": "loop.core_end", "loop.count": "num_loops"}
PER_LAYER = {"attention.head_count", "attention.head_count_kv"}
CTRL = {".loop_attn_ctrl_": ".loop_attn_", ".loop_ffn_ctrl_": ".loop_mlp_"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--base", help="plain bailingmoe3 GGUF whose non-loop tensors replace the source's")
    ap.add_argument("--tol", type=float, default=1e-6, help="largest difference of F32 base tensors (default 1e-6)")
    args = ap.parse_args()

    src = GGUFReader(args.src)
    arch = src.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if arch != OLD[:-1]:
        sys.exit(f"architecture is {arch!r}, expected {OLD[:-1]!r}")

    def key(name: str):
        return src.fields[OLD + name].contents()

    start, end, count, n_layer = key("loop.start"), key("loop.end"), key("loop.count"), key("block_count")
    if not 0 < start < end <= n_layer or count < 2:
        sys.exit(f"invalid loop: [{start}, {end}) x {count} of {n_layer} layers")
    n_core = end - start
    visits = list(range(start)) + [start + v % n_core for v in range(n_core * count)] + list(range(end, n_layer))

    base = None
    if args.base:
        base = GGUFReader(args.base)
        barch = base.fields[gguf.Keys.General.ARCHITECTURE].contents()
        if barch != NEW[:-1]:
            sys.exit(f"base architecture is {barch!r}, expected {NEW[:-1]!r}")
        for k in ("block_count", "embedding_length", "expert_count", "vocab_size"):
            if base.fields[NEW + k].contents() != key(k):
                sys.exit(f"base {k} differs")
        if base.fields.get(NEW + "nextn_predict_layers") and base.fields[NEW + "nextn_predict_layers"].contents():
            sys.exit("base has MTP layers; use a file without them")

    # metadata: the source's, with the base's file type and quantization version when the base supplies the weights
    meta = base if base is not None else src
    w = GGUFWriter(args.dst, arch=NEW[:-1], endianess=src.endianess)
    for f in src.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        name, val = f.name, f.contents()
        if name in (gguf.Keys.General.FILE_TYPE, gguf.Keys.General.QUANTIZATION_VERSION) and meta is base:
            if name not in base.fields:
                continue
            val = base.fields[name].contents()
        if name.startswith(OLD):
            k = name[len(OLD):]
            if k == "block_count":
                val = len(visits)
            elif k in PER_LAYER and isinstance(val, list):
                if len(val) != n_layer:
                    sys.exit(f"{name} has {len(val)} entries, expected {n_layer}")
                val = [val[p] for p in visits]
            name = NEW + RENAME.get(k, k)
        sub = f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None
        w.add_key_value(name, val, f.types[0], sub_type=sub)

    query: list = [None] * (2 * n_core)
    loop_tensors, plain = [], {}
    for t in src.tensors:
        name = t.name
        if name.endswith(".loop_msg_query.weight"):
            i = int(name.split(".")[1]) - start
            m = np.asarray(t.data, dtype=np.float32)
            if not 0 <= i < n_core or m.shape[0] != 2:
                sys.exit(f"unexpected {name} {m.shape}")
            query[2 * i], query[2 * i + 1] = m[0], m[1]
        elif ".loop_" in name:
            for a, b in CTRL.items():
                name = name.replace(a, b)
            loop_tensors.append((name, t.data, t.tensor_type))
        else:
            plain[name] = t
    if any(q is None for q in query):
        sys.exit("loop_msg_query rows missing")
    loop_tensors.append(("loop_res_query.weight", np.ascontiguousarray(np.stack(query)), gguf.GGMLQuantizationType.F32))

    tensors = []
    if base is None:
        tensors = [(n, t.data, t.tensor_type) for n, t in plain.items()]
    else:
        btensors = {t.name: t for t in base.tensors}
        if btensors.keys() != plain.keys():
            sys.exit(f"base tensor names differ: {sorted(btensors.keys() ^ plain.keys())[:8]}")
        worst = 0.0
        for n, t in plain.items():
            b = btensors[n]
            if list(b.shape) != list(t.shape):
                sys.exit(f"{n}: shape {list(b.shape)} vs {list(t.shape)}")
            if b.tensor_type == t.tensor_type == gguf.GGMLQuantizationType.F32:
                d = float(np.abs(np.asarray(b.data) - np.asarray(t.data)).max())
                worst = max(worst, d)
                if d > args.tol:
                    sys.exit(f"{n}: F32 base tensors differ by {d:g} (> {args.tol:g}); not the frozen base")
            tensors.append((n, b.data, b.tensor_type))
        print(f"base: {len(plain)} tensors from {args.base}, F32 tensors agree within {worst:g}")

    tensors += loop_tensors
    for name, data, tt in tensors:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, tt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, data, _ in tensors:
        w.write_tensor_data(data, tensor_endianess=src.endianess)
    w.close()
    print(f"{args.dst}: {len(visits)} visits of {n_layer} layers (core [{start}, {end}) x {count}), {len(tensors)} tensors")


if __name__ == "__main__":
    main()
