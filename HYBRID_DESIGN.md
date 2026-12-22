# Hybrid design

Date: 2026-08-02
Status: Phases 0-3 are implemented behind default-off feature flags. Async prefetch is validated for no-MTP execution. Warmcache plus MTP is guarded off by default after deterministic controls failed for both synchronous and async warm residency. Phase 4 includes a strictly guarded static no-sync experiment and request-boundary fixed-tier adaptation; double-buffered counts are not implemented. A strict offline layer-variable static placement prototype, prompt-balanced profile aggregation, atomic request checkpoints, session-local usage export, and CPU cold timing are implemented. The upstream bounded RAM prompt cache is validated for single-slot A -> B -> A restoration with dynamic MTP-2 and MTP-3 when divergent branches are routed through its save/load path. The production decode winner remains fixed placement with W=0. Draft KV q4_0/q4_0 reached a measured MTP-2 median of 46.433 token/s; optional cold-row reuse later reached 46.508 token/s but remains default-off because the measured gain was only 0.31%.

## Goals and non-goals

The hybrid extends llama-wackMall's generic expert tier. The existing llama.cpp CUDA graph, attention kernels, model graph builders, target/draft contexts, speculative verification, and MTP rollback stay authoritative.

In scope:

- strict import of a LuceBox Spark hotness table;
- persistent expert usage compatible with the existing wackMall CSV;
- a small bounded warm LRU after the fixed hot range;
- synchronous promotion and a bounded asynchronous H2D implementation;
- telemetry and hard validation;
- no-MTP and MTP-1/2/3 correctness and performance measurements.

Out of scope:

- LuceBox server, qwen35moe dense/attention graphs, KVFlash, custom sampling, or speculative implementation;
- forced MMQ or non-native PTX builds;
- speculative expert prediction in the first implementation;
- multi-request cache mutation before explicit ownership and locking exist.

## Phase 1: profile conversion

`tools/convert_luce_spark_profile.py` has three independent parsers:

1. Spark dense CSV parser.
2. GGUF metadata reader for scalar/string metadata only.
3. wackMall sparse CSV writer and validator.

The Spark parser requires the dimension header and exactly `n_layer` data rows with exactly `n_expert` unsigned integer counts each. It rejects extra rows, short rows, negative values, floating point values, empty cells, trailing fields, and values beyond signed 64-bit range (the native wackMall parser's limit). It does not normalize counts or infer row order: row index is the layer ID and column index is the expert ID because the source header explicitly declares that format.

The GGUF reader validates magic/version, metadata types, `general.architecture`, `<arch>.block_count`, `<arch>.nextn_predict_layers`, `<arch>.expert_count`, and `<arch>.expert_used_count`. It reads only metadata and skips tensor payloads. The profile layer count must equal `block_count - nextn_predict_layers`; this explicitly excludes appended MTP heads from a base-model hotness profile. The output contains one `layer,expert,count` row for every dense source cell, including zero counts by default, so ordering and expert coverage remain explicit. An optional `--drop-zero` may be used only when requested.

The output path must differ from the input path and an existing output is
always rejected. The file is written to a sibling temporary path, flushed, and
published with an exclusive hard link, so a concurrent writer cannot be
overwritten. Conversion statistics report dimensions, total selections,
non-zero entries, zero entries, per-layer totals, count range, and model
metadata. The report states that Spark CSV has no source-model fingerprint.

Raw conversion preserves every source count exactly. The explicit
`--placement-slots S` mode is a separate, non-silent policy: it keeps each
layer's top-S order but emits bounded scores S..1 and zeros elsewhere. This
prevents large lifetime Spark counts from dominating wackMall's online
adaptation score for an entire request.

### Request-balanced profiles and profile bank

`LLAMA_EXPERT_USAGE_MODE=session` exports only observations made by the current
process; the default `cumulative` mode retains the legacy seed-plus-observation
behavior. `scripts/collect_expert_profiles.sh` starts a fresh server for every
corpus item and accepts an explicit `PROFILE_IDS` split. It validates that each
usage total equals the JSON selection total before aggregation.

The server enables request-scoped collection before model/context creation.
Count buffers produced by internal target and MTP warm-up graphs are cleared
without updating scores, cumulative counts, session counts, hit statistics, or
adaptation dwell. The first validated request opens collection through
`request_begin()`. Non-server callers retain context-lifetime collection.

`tools/aggregate_expert_profiles.py` validates every sparse profile against the
GGUF dimensions, normalizes each prompt independently, applies optional prompt
weights, and refuses to overwrite output. This prevents long generations from
silently dominating a mixed production profile. The intended profile bank is
static and process-scoped: general, coding, tools, or other profiles are chosen
through `LLAMA_EXPERT_HOT` at server start or a safe between-request restart;
profiles are never swapped during an MTP verify batch.

### Layer-variable fixed placement

`tools/optimize_expert_placement.py` reads the GGUF tensor directory and derives
the exact bytes of one routed expert in every layer. It accepts either an
explicit MiB budget or the byte budget of a uniform reference S, a per-layer
floor/cap, and optional measured `cpu_cold_ms/cold_hits` cost multipliers. The
output manifest records model architecture/dimensions/file size, source-profile
SHA-256, exact per-layer slot bytes, budgets, and totals.

`LLAMA_EXPERT_PLACEMENT` loads this manifest together with its matching
`LLAMA_EXPERT_HOT` profile. Runtime validation checks dimensions, architecture,
source-profile SHA-256, per-layer tensor bytes, totals, slot bounds, physical
free VRAM, and the ordinary LUT/sentinel invariants. The prototype initially
requires W=0 and adaptation off. Each layer allocates `S[layer] + 1` slots;
the final slot remains its zero sentinel. MTP sees a static mapping for the
whole request.

This feature is deliberately not sized for one GPU. `--fixed-budget-mib`,
`--reference-slots`, `--min-slots`, and `--max-slots` allow offline layouts for
larger cards. `LLAMA_EXPERT_VRAM_RESERVE_MIB` controls the conservative
post-load reserve (default 512 MiB). `LLAMA_EXPERT_WARM_AUTO_MAX` raises the
default W=auto cap of four only when a larger GPU has been measured. Defaults
remain the tested 6-GiB-safe behavior.

## Phase 2: synchronous warmcache

### Configuration

```
LLAMA_EXPERT_WARM_SLOTS=0
LLAMA_EXPERT_WARM_POLICY=lru
LLAMA_EXPERT_WARM_RESET=request
LLAMA_EXPERT_WARM_PREFETCH=0
LLAMA_EXPERT_WARM_ADMISSION=immediate
LLAMA_EXPERT_WARM_ADMISSION_WINDOW=8
```

`W=0` takes the existing allocation and update path without new copies or
policy work. Only `lru` is accepted. Invalid warm settings log a clear error
and disable the warm tier. In server mode, `request` rebases LRU ages after
request validation and before sampler/graph launch; it does not alter slot
ownership. `persistent` retains ages for the context lifetime. Other
executables retain context-lifetime ages unless they call `request_begin()`.

The synchronous MVP supports integer W and `auto`. Auto consumes only the
remaining slot budget after the fixed tier and sentinel, and is deliberately
capped at four slots. A forced integer is clamped down safely and the effective
value is logged. Admission can be immediate, second-hit, or decayed frequency;
the latter two use the explicit graph window. Defaults preserve immediate LRU
behavior.

### Layout

With warmcache enabled, each routed expert weight store allocates:

```
fixed:    slots [0, S)
warm:     slots [S, S + W)
sentinel: slot  S + W
```

All matrices in one layer share the same logical slot ownership. Slot mutation is a layer transaction across gate/up/down or gate_up/down stores.

Host state per layer:

```
fixed_expert[S]
fixed_dwell[S]
warm_expert[W]
warm_last_use[W]
lut_host[N]
score[N]
cumulative[N]
clock
```

The existing CPU mask remains derived state: zero for fixed or ready warm experts, one for sentinel-mapped experts. The GPU LUT is published from `lut_host` after all weight slices and host reverse maps are ready.

### Synchronous update transaction

The completed graph writes selection counts. After the existing scheduler barrier, each layer update executes in this order:

1. Snapshot counts and classify every selection against the pre-update LUT.
2. Accumulate fixed hits, warm hits, cold hits, total selections, and long-term score.
3. Touch resident warm entries in deterministic selection order available from the counter source. If only aggregate counts are available, touch each selected expert once in ascending expert ID and record the limitation; exact routing order requires a later trace buffer.
4. Run at most one fixed-tier adaptation decision on a copy of the ownership
   state. If its source was warm, the old warm slot becomes empty in that copy.
5. Sort cold candidates by count descending, then expert ID ascending.
6. Admit at most W candidates into empty or least-recently-used slots; a slot
   already written in this transaction is protected from a second eviction.
7. Copy every weight slice synchronously before publishing the transaction's
   LUT and mask.
8. Commit the ownership state and upload the derived LUT/mask once.
9. Validate host invariants and zero consumed counters.

`ggml_backend_tensor_set()` has no recoverable status result. The old published
host mapping remains valid until all synchronous writes return, but a backend
or process failure aborts the run; it cannot be converted into a cold fallback
inside this API.

### LRU semantics

- Fixed hits never change fixed placement or warm age.
- Warm hits increment the layer clock and update one warm timestamp.
- A cold miss may fill one warm slot after its current CPU computation is complete.
- Empty warm slots precede eviction.
- Eviction selects the smallest timestamp; slot index breaks ties.
- Repeated selection of one expert in a batch causes one residency operation and contributes its full count to statistics.
- Fixed adaptation and warm LRU never share dwell/timestamp state.

### MTP safety

The current synchronous update remains after `process_ubatch()` completion and
the existing scheduler synchronization. Therefore one target verify graph sees
an immutable LUT and immutable slot contents for all of its tokens. Counts from
the verify graph may update the cache only for a later graph. The MTP draft
graph uses the next-token layer, which is not in the base-layer tier store.

Warmcache remains opt-in. Deterministic 64-token MTP-2 controls failed for both
synchronous and asynchronous warm residency even though no-MTP hashes matched.
MTP-2 warm residency is now allowed for controlled testing so that the guard
can be re-evaluated with the current backend-sampling and reasoning-budget
path. MTP-1 and MTP-3 remain guarded by default. The fixed tier remains active
in all cases. `LLAMA_EXPERT_WARM_MTP_EXPERIMENTAL=1` continues to bypass the
guard for MTP-1 and MTP-3 diagnostics. The historical failure and first
divergent token are recorded in `HYBRID_EXPERIMENTS.md`.

## VRAM auto-fit

The existing tier initialization runs after model, KV, and compute allocation.
It measures physical free VRAM at that point and subtracts a 512 MiB safety
reserve by default. `LLAMA_EXPERT_VRAM_RESERVE_MIB` makes the reserve explicit
for cards with different display/runtime headroom; reducing it is an expert
override and must be followed by graph-capture and long-context OOM tests.

The allocation decision is:

```
available = max(0, free_vram - safety_reserve)
fixed_effective = min(requested_fixed, available / bytes_per_all_layer_slot)
available -= fixed_effective * bytes_per_all_layer_slot
warm_effective = min(requested_warm, available / bytes_per_all_layer_slot)
```

This preserves the requested priority: dense model, KV, compute, reserve, fixed
hot slots, then warm slots. Both requested and effective S/W plus total GiB are
logged. `W=1`, `W=2`, and `W=4` are the initial 6-GiB benchmark sizes; integer W
and `LLAMA_EXPERT_WARM_AUTO_MAX` allow larger measured configurations elsewhere.

## Phase 3: asynchronous prefetch

The asynchronous state machine adds per warm slot:

```
EMPTY
READY(expert, generation)
COPYING(expert, generation, event)
```

Rules:

- A `COPYING` slot is never present as a valid expert LUT entry.
- The evicted mapping is removed only when it is safe to replace the slot. Until then, a new miss may be dropped instead of blocking.
- Host expert storage must be pinned or registered for true asynchronous H2D.
- One dedicated prefetch stream is used initially on sm_75.
- All slices are enqueued on that stream and one completion event closes the transaction.
- A worker waits for the copy event without holding tier metadata. The main
  update path polls completed jobs only after the current graph barrier and
  publishes the LUT for a later graph. It never makes the compute stream wait
  for an incomplete copy; the sentinel/CPU path wins instead.
- A maximum of two fills are in flight by default.
- Shutdown drains events before freeing host or device buffers.

Configuration is:

```
LLAMA_EXPERT_WARM_PREFETCH=1
LLAMA_EXPERT_PREFETCH_STREAMS=1
LLAMA_EXPERT_PREFETCH_MAX_INFLIGHT=2
```

Only one stream is accepted on the GTX 1660 Ti. Pinned staging buffers are
allocated through the CUDA backend host-buffer type. One event closes all
gate/up/down slice copies for a layer. In-flight slots are removed from the
LUT, protected from eviction, and represented separately from READY ownership.
Layer admission priority rotates so a global in-flight cap cannot starve later
layers.

The first algorithm is reactive: a cold selection is computed on CPU for the current graph and scheduled for a later graph. No predictor is used.

Graph lifetime must be explicit. A slot cannot be evicted while a submitted target graph may reference its generation. The safe initial implementation keeps the existing post-ubatch barrier even with asynchronous H2D, using async copies only to overlap the next graph's unrelated work. Removing the barrier is a distinct Phase 4 change.

## Phase 4: overlap and synchronization

Instrumentation precedes synchronization changes. Timers are runtime-disabled by default and cover:

- router GPU compute and host readback;
- hot GPU expert path;
- cold CPU expert path;
- H2D and D2H bytes/time;
- scheduler global synchronization;
- event wait;
- hot/cold combine;
- sampling;
- MTP draft and verification.

Candidate changes, in order:

1. Skip the tier-specific unconditional barrier when tier mutation and tier stats are both disabled, relying on the normal output dependency.
2. Harvest adaptation counts after each synchronized graph but publish fixed repins only at request boundaries.
3. Keep CUDA graph capture/reuse disabled while expert weights can be overwritten; investigate targeted graph invalidation separately.
4. Use pinned cold-output buffers and enqueue combine upload after CPU completion.
5. Replace global tier waits with backend/slot events only after graph ownership is tracked.

No synchronization change is accepted based on GPU utilization alone. It must preserve deterministic controls and improve median 2,000-token sustained decode.

### Static no-sync upper-bound experiment

`LLAMA_EXPERT_STATIC_NO_SYNC=1` removes only the expert-tier post-graph
barrier. It becomes active only when all of the following hold:

```
LLAMA_EXPERT_ADAPT=0
LLAMA_EXPERT_WARM_SLOTS=0
LLAMA_EXPERT_STATS=0
LLAMA_EXPERT_USAGE=0 or unset
LLAMA_EXPERT_STATS_JSON=0 or unset
```

Invalid flag values or any active consumer reject the mode with a diagnostic
and preserve the synchronized path. In the accepted mode the fused cold op is
given no count tensor, prompt-only count nodes are omitted, `update()` is a
defensive no-op, and `process_ubatch()` does not execute the tier-specific
`ggml_backend_sched_synchronize()`. Normal output, sampling, and MTP dependency
synchronization remains authoritative.

The isolated 3x2,000-token comparison improved the static median by only 0.612
percent. This is an upper-bound result for the removed tier barrier, so it does
not justify double-buffered counts or lock-free adaptation on this hardware.

## Statistics

Existing text stats and `LLAMA_EXPERT_USAGE` remain supported. Optional JSON at
`LLAMA_EXPERT_STATS_JSON` is written at orderly shutdown and contains the model
description, per-layer counts and fixed-slot counts, total/min/max fixed slots,
S/W, hit categories, repins, warm promotions/evictions, transfer counters,
timing buckets, and decode fields.

MTP draft width is wired from parsed common parameters and appears in `mtp_n`.
`LLAMA_EXPERT_TIMING=1` measures the completed fused CPU cold node per layer and
populates `cpu_cold_runs`, `cpu_cold_ms`, `cpu_gate_up_ms`,
`cpu_activation_ms`, `cpu_down_ms`, and the matching aggregate phase totals.
It is off by default. Profiling adds barriers at the phase boundaries and is
therefore diagnostic, not a production mode. Context, decode timing, GPU
expert time, and synchronization time are not yet wired into the expert-tier
module and remain literal zero; the benchmark client, server log, and external
timeline tools provide request-level values. Runtime counters use uint64 and
duration totals use milliseconds.
Async runs additionally expose `cpu_async`, `cpu_async_jobs`, and
`cpu_async_wait_ms`; the configured Down prefetch distance is recorded as
`cpu_down_prefetch`, and the row traversal mode as `cpu_reuse_rows`.
For all three output variables, the literal value `0` now means disabled and
does not create a file named `0`.

### CPU cold scheduling and MTP parameters

The fused cold op already uses scheduler-owned persistent scratch for quantized
input, gate/up intermediates, activation, row maps, and atomic chunk counters;
there is no per-token heap allocation to remove. `LLAMA_EXPERT_CPU_CHUNK`
parameterizes only the singleton expert row chunk (power of two, 16..256), with
64 preserving the original implementation. Individual dot products and output
ownership do not change, so the tested chunk sweep was bit-identical. This knob
targets CPU topology and is independent of CUDA generation.

`LLAMA_EXPERT_CPU_ACT_PARALLEL=1` additionally distributes activation and
intermediate quantization by quantization block when only a few cold expert
columns are present. It is experimental and defaults to `0`. The option is
independent of CUDA architecture and may help CPUs with more physical cores,
but the Ryzen 7 4800H measurement showed that this phase accounts for only a
small part of cold compute. It must be selected by measurement rather than
core-utilization appearance.

`LLAMA_EXPERT_CPU_PIPELINE=1` removes the barriers between the gate/up,
activation and down phases for graphs of up to 8 tokens. The thread that
finishes the last gate/up rows of an expert computes its activation, then the
down rows of that expert may start, split into smaller parts than without the
option. It defaults to `0`, is bit-identical and replaces the work split of
`LLAMA_EXPERT_CPU_ACT_PARALLEL` for these graphs. On the Ryzen 7 4800H it saved
about 4% of the cold compute time of Qwen4.

`GGML_CPU_MOE_IQ_REPACK=1` (default `0`, needs `GGML_CPU_MOE_PIPELINE=1`) keeps a
second copy of the merged gate/up rows of IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS
and IQ3_S experts in RAM, in a form that stores every weight in its own bits
instead of a grid index. The stock dot products of these types are limited by
the grid lookups on AVX2 CPUs, the wide form is limited by the RAM bandwidth.
The dot products are bit-identical. A helper thread converts an expert after
the CPU used it for the first time and the stock code serves it until then. The
copy takes 1.2 to 1.6 times the size of the converted rows, at most
`GGML_CPU_MOE_IQ_REPACK_MIB` (default 8192). With the option on, the best
`LLAMA_ARG_THREADS` is the number of cores rather than of SMT threads.

`LLAMA_EXPERT_CPU_DOWN_PREFETCH=0..8` optionally issues software prefetches for
future Down-weight rows. It defaults to `0`, so the established inner loop is
unchanged. This knob is CPU/cache dependent; a distance of one regressed on
the Ryzen 7 4800H and is not recommended there.

`LLAMA_EXPERT_CPU_REUSE_ROWS=1` is a separate MTP-oriented memory-bandwidth
experiment. When two or more tokens in the same graph select the same cold
expert, the Gate/Up and Down loops traverse output rows first and token columns
second. Each quantized weight row can therefore remain in cache across those
dot products. Every individual dot product, destination, and combine remains
unchanged; single-token/single-column work follows the original loop. The
default is `0` because the measured GTX/Ryzen gain is only about three tenths
of one percent, while CPU cache hierarchies and MTP batch overlap vary widely.
It is expected to be most relevant when a faster GPU makes CPU cold work the
bottleneck, but must be selected by a sustained A/B measurement.

An Nsight Systems trace of the static MTP-2 path found many synchronization
calls inside normal cross-backend graph execution even after the separate tier
barrier was disabled. Removing those waits safely requires moving router/input
readback before hot work, running the CPU cold split asynchronously, and waiting
only before the cold result upload/combine. That is a distinct experiment from
`LLAMA_EXPERT_STATIC_NO_SYNC`; it must remain feature-gated because it changes
backend scheduling and tensor lifetime rather than only tier bookkeeping.

### Experimental asynchronous CPU cold split

`LLAMA_EXPERT_CPU_ASYNC=1` enables a guarded implementation of the ordering
required by the timeline analysis. The graph builder expands the cold branch
immediately after router outputs, before the hot expert branch. A CPU backend
split containing exactly one `GGML_OP_MOE_COLD` node is dispatched to a lazy,
persistent coordinator thread. Cross-backend input copies still complete
before dispatch, and the backend's synchronize callback joins the job before
the cold output is uploaded for the CUDA combine. Backend destruction drains
the job and joins the coordinator.

All other CPU graphs remain synchronous. `cpu_async_jobs` and
`cpu_async_wait_ms` report dispatches and the remaining join wait. The mode is
off by default and does not alter expert ownership, LUTs, MTP state, KV state,
or numerical operations. It preserved hashes both with MTP-2 and without MTP,
but regressed throughput on the Ryzen/GTX system; it is retained only for
measured use on different CPU/GPU balances.

The benchmark runner also exposes draft `K/V` types, `p_min`, and backend
sampling. These are existing llama.cpp features, not hybrid arithmetic. On the
GTX 1660 Ti, MTP-2 with draft q4_0/q4_0 is the measured winner; other GPUs may
select different types without changing the placement/cache implementation.
The runner additionally records `CPU_ASYNC`, `CPU_DOWN_PREFETCH`,
`CPU_REUSE_ROWS`, and `LOAD_MODE` (`mmap` by default), so heterogeneous results
are not silently mixed.

## Validation and abort diagnostics

Validation checks every layer after initialization and every mutation:

- every occupied fixed/warm slot owns one in-range expert;
- fixed and warm reverse maps are disjoint;
- each expert has at most one slot;
- `lut_host` agrees with reverse maps;
- all other experts map to the final sentinel;
- CPU masks equal the derived residency state;
- the host sentinel slot is unowned;
- fixed slots are never selected by LRU.
- every pending expert is unique, cold/sentinel-mapped, and paired with one
  empty warm slot;
- a pending slot cannot be selected as an eviction target.

On failure the diagnostic includes layer, state, request ID, and MTP step
(`-1` until that context is plumbed), plus expert/slot detail emitted by the
state validator where relevant, then aborts. Cheap host assertions run after
initialization, mutation, request-age reset, and stats emission. Device LUT and
sentinel-byte readback is not implemented in this MVP.

## Benchmark gate

### Physical prefill ubatch sizing

`LLAMA_CMOE_PREFILL_MIN_TOKENS` (default four times the decode ubatch) is the
prompt length above which the server uses the prefill ubatch. When a prefill
graph runs out of GPU memory after its reserve fit, the server halves the
prefill ubatch and restarts the prompt (`LLAMA_CMOE_PREFILL_STEPDOWN=1`).
`GGML_SCHED_PREFETCH_BIND=1` (default `0`) places the expert copies of a prompt
graph in the lent slot 0, so the compute buffer does not hold a second one.

`LLAMA_CMOE_BATCH` and `LLAMA_CMOE_UBATCH` configure maximum logical and
physical graph sizes. They do not pad a one-token decode or an MTP verify graph
to that maximum. The same context can therefore process prompt chunks with a
large physical ubatch and retain 1--3 token decode graphs without an explicit
phase switch.

The default-off cmoe phase-batching experiment adds separate prefill and decode
logical/physical caps while keeping allocation at the maximum requested pair.
It is limited to `-np 1`; the server changes the runtime memory-split cap before
`pre_decode()`, at a point where no target graph from the next phase has been
submitted. It does not mutate KV, SSM, MTP rollback state, expert placement, or
the scheduler reserve. Repeated requests may switch phases repeatedly in the
same process. Because actual MTP verify batches are already far below 32 tokens,
the decode cap is mainly a correctness and measurement control rather than an
assumed optimization.

The maximum graph is reserved before expert-tier auto-fit, so physical ubatch
and fixed hot slots compete for VRAM. This is intentionally a runtime tradeoff:
the benchmark runner records requested batch/ubatch and the effective fixed
slot count parsed from the server log. A target GPU should sweep physical
ubatch under its normal context, KV, MTP, and safety-reserve settings, then keep
separate balanced and TTFT-max presets if the auto-fit boundary removes a hot
slot. No GPU-specific batch value is embedded in the tier implementation.

The benchmark script runs a warm-up process and a fresh measured
server process for each repetition. It fixes model/prompt/context/KV/batch/
ubatch/temperature/output length and records raw logs plus a summary. The
separate adaptive multi-request regression exercises repeated requests in one
server process and atomic usage checkpoints. A serious candidate
gets at least three repetitions and reports the median. The primary metric is
sustained decode over 2,000 output tokens.

Stop a direction on output corruption, rollback failure, hang, Xid, OOM, a
greater than 3 percent regression, or higher GPU utilization with lower
throughput. Frequency admission removed most synchronous copy churn. Async W=2
then matched the no-MTP control hashes and recovered the short-run regression,
but its first 2,000-token no-MTP run was 3.20% below the three-run W0 median and
diverged at token 86, so the sustained async direction also hit a stop gate.
Warm+MTP changed deterministic output for both sync and async modes and is
guarded off. The earlier nondeterministic fault resolves to
`dequantize_row_q4_0`; three later 2,000-token release repetitions completed,
but do not prove that independent fault fixed. The guarded Phase 4 upper-bound
experiment is complete. Request-boundary adaptation is implemented under a
shared target/draft graph guard. CUDA graph capture/reuse is disabled for
mutable expert weights after reproducing the second-request failure with valid GEMM
dimensions and eliminating it with graph caching disabled. See
`HYBRID_EXPERIMENTS.md` for exact evidence and limitations.
