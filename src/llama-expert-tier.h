#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <vector>

struct llama_model;

// expert hot-tiering: pins the most-used routed experts of each MoE layer in
// GPU memory; the remaining (cold) experts are computed on the CPU.
//
// enabled via env:
//   LLAMA_EXPERT_HOT   - path to heat csv with header "layer,expert,count"
//                        (seed; optional if LLAMA_EXPERT_ADAPT=1)
//   LLAMA_EXPERT_S     - hot slots per layer (default 16)
//   LLAMA_EXPERT_PLACEMENT - optional validated per-layer static-slot manifest;
//                            requires W=0 and adaptation off
//   LLAMA_EXPERT_TMAX  - max n_tokens for the hot/cold path (default 16);
//                        warm H2D admits only on graphs at or below this size
//   LLAMA_EXPERT_STATS - dump cold-hit stats at exit ("1" = stderr, "0" = off, else path)
//   LLAMA_EXPERT_ADAPT - 1: online repin of hot slots (decay + hysteresis)
//   LLAMA_EXPERT_USAGE - dump learned hot set at exit (heat csv path, "0" = off)
//   LLAMA_EXPERT_USAGE_MODE - cumulative (seed + observations, default) or
//                             session (only observations from this process)
//   LLAMA_EXPERT_USAGE_CHECKPOINT - request (default) or exit; request writes
//                                   the usage profile atomically on completion
//   LLAMA_EXPERT_ADAPT_INTERVAL - request (default) or graph. MTP always uses
//                                 request-boundary publication.
//   LLAMA_EXPERT_ADAPT_CUDA_GRAPHS - 0 (default) disables CUDA graph caching
//                                    while repinning; 1 is unsafe/diagnostic
//   LLAMA_EXPERT_STATS_JSON - dump machine-readable stats (path, "0" = off)
//   LLAMA_EXPERT_TIMING - 1: collect optional per-layer CPU cold-node wall time
//   LLAMA_EXPERT_CPU_CHUNK - singleton cold-expert row chunk, power of two 16..256
//   LLAMA_EXPERT_CPU_ACT_PARALLEL - 1: split activation/quantization across
//                                   quant blocks when cold columns are sparse
//   LLAMA_EXPERT_CPU_PIPELINE - 1: up to 8 tokens: each cold expert moves on from
//                               gate/up over activation to down by itself, no
//                               barriers between the phases (default 0)
//   LLAMA_EXPERT_CPU_ASYNC - 1: experimental CPU-cold/GPU-hot layer overlap
//   LLAMA_EXPERT_CPU_DOWN_PREFETCH - down-weight row prefetch distance, 0..8
//   LLAMA_EXPERT_CPU_REUSE_ROWS - 1: reuse weight rows across repeated MTP experts
//   LLAMA_EXPERT_CPU_MULTI_ROW - 1: AVX2 K-quant/IQ4_XS dots share decoded weight
//                                blocks across repeated MTP expert selections
//   LLAMA_EXPERT_CPU_FUSED_GATE_UP - 1: AVX2 Q4_K Gate/Up dots share Q8_K
//                                    activation loads (default 0)
//   LLAMA_EXPERT_SHARED_HOT_IDS - 1: reuse one per-layer hot-slot ID mapping
//   LLAMA_EXPERT_SKIP_SENTINEL - 1: CUDA MMVQ early-exits cold expert slots that
//                                map to the zeroed sentinel (default 0 until
//                                measured on the target GPU)
//   LLAMA_EXPERT_BW_PROFILE - JSON from bench_expert_bw.py; cpu-heavy keeps W
//                            only when 0 < q* < 1 (capped copies); MTP still W=0
//   LLAMA_EXPERT_WARM_SLOTS - extra bounded warm slots/layer (default 0)
//   LLAMA_EXPERT_WARM_AUTO_MAX - cap for W=auto (default 4; tune on larger GPUs)
//   LLAMA_EXPERT_WARM_POLICY - warm replacement policy (currently lru)
//   LLAMA_EXPERT_WARM_RESET - request or persistent LRU aging
//   LLAMA_EXPERT_WARM_ADMISSION - immediate, second-hit, or frequency
//                                 (default immediate)
//   LLAMA_EXPERT_WARM_ADMISSION_WINDOW - graph window/half-life (default 8)
//   LLAMA_EXPERT_WARM_REPLACE_RATIO - frequency hysteresis vs occupant
//                                 (default 1.0; candidate must exceed
//                                 ratio * occupant, e.g. 1.5)
//   LLAMA_EXPERT_WARM_PREFETCH - 0: synchronous fill; 1: asynchronous H2D fill
//   LLAMA_EXPERT_PREFETCH_STREAMS - async streams (currently exactly 1)
//   LLAMA_EXPERT_PREFETCH_MAX_INFLIGHT - global in-flight copy limit (default 2)
//   LLAMA_EXPERT_VRAM_RESERVE_MIB - conservative post-load reserve (default 512)
//   LLAMA_EXPERT_WARM_MTP_EXPERIMENTAL - 1 bypasses the default MTP warm guard
//   LLAMA_EXPERT_STATIC_NO_SYNC - 1 skips the tier-update barrier only when
//                                 adaptation, warm slots, and stats are disabled
//   LLAMA_EXPERT_RAM_LOCK_GIB - mlock this many GiB of the cold experts with the
//                               highest seed scores (static tier only)
//   LLAMA_EXPERT_LEND_FULL - 0: fully pinned hot-set layers keep their memory during
//                            prefill (default 1: they lend it to the expert prefetch)
//   LLAMA_EXPERT_LEND_PARTIAL - 1: the partial stores (fixed and warm slots, no adaptation)
//                               lend their memory too, in slot-sized runs, and the scheduler
//                               takes its GGML_SCHED_PREFETCH_EXPERTS slots only from the
//                               tier; the stores are restored from the published LUT before
//                               the next graph at or below LLAMA_EXPERT_TMAX, and before any
//                               tier write into them (default 0)
//   LLAMA_EXPERT_LEND_COMPUTE - 1: with LLAMA_EXPERT_LEND_PARTIAL on a backend with buffer
//                               aliases (CUDA), a graph above LLAMA_EXPERT_TMAX takes its
//                               compute buffer from the stores when an own one does not fit;
//                               the tier is then fitted without the reserved compute buffers
//                               and holds more slots. The stores written that way are restored
//                               like the lent prefetch regions (default 0)
//   LLAMA_EXPERT_LEND_COMPUTE_KEEP_MIB - free device memory an own compute buffer must leave;
//                                        below it the stores lend (default 64)
//   LLAMA_EXPERT_LEND_KV - 1: the KV memory above the used cells holds more hot experts (CUDA with
//                          virtual memory management, single KV stream, needs LLAMA_EXPERT_LEND_PARTIAL
//                          and LLAMA_EXPERT_DECODE_REPLAN_INTERVAL). The KV cache takes it back in
//                          chunks of 2 MiB before the context grows into it, a later replan fills it
//                          again when the context is shorter (default 0)
//   LLAMA_EXPERT_LEND_KV_MIN_CELLS - cells that are never lent (default 4096)
//   LLAMA_EXPERT_LEND_KV_MARGIN - free cells a replan leaves above the used ones (default 1024)
//   LLAMA_EXPERT_LEND_KV_FILL - empty slots a replan fills per layer (default 4)
//   LLAMA_EXPERT_LEND_KV_LAYERS - a,b,..: with LLAMA_EXPERT_LEND_KV and LLAMA_EXPERT_HOT_SET: physical layers whose
//                          experts all lie in the free KV memory, the first one in the highest cells. A layer goes back
//                          to the CPU when the context grows into its cells, and returns before a graph at or below
//                          LLAMA_EXPERT_TMAX when they are free again (default: none, no replan needed)
//   LLAMA_EXPERT_LEND_RESTORE_STAGED - 1: restore lent regions through two pinned staging
//                                      buffers on their own stream (default 0: one blocking
//                                      copy per expert slice)
//   LLAMA_EXPERT_LEND_VERIFY - 1: debug, compare each returned region with the host
//                              weights before and after its restore, and every hot
//                              store at each decode replan (default 0)
//   LLAMA_EXPERT_TAIL_SKIP - R > 0: cold experts that every token of the batch
//                            routes at 0-based top-k rank >= R are skipped
//                            (zero contribution, no renormalisation; lossy)
//   LLAMA_EXPERT_PAGE_PREFETCH - top-m predicted experts of the next layer whose
//                                cold slabs are read ahead from the page cache
//                                (0 = off, default)
//   LLAMA_EXPERT_PROMPT_REPLAN - N > 0: after a prompt, up to N fixed residents per
//                                layer that the prompt routed to least are swapped
//                                for its most-routed cold experts (static tier only,
//                                once before the first decode graph; default 0)
//   LLAMA_EXPERT_PROMPT_REPLAN_MIN_TOKENS - prompts with fewer counted tokens keep
//                                the hot set (default 128)
//   LLAMA_EXPERT_PROMPT_REPLAN_UBATCH - graphs with at least this many tokens are
//                                counted as prompt, smaller ones trigger the
//                                replan (default 32)
//   LLAMA_EXPERT_PROMPT_REPLAN_SEED_WEIGHT - w >= 0: an expert's value is its share of
//                                the prompt's selections + w x its share of the
//                                seed/learned score (default 0 = prompt only)
//   LLAMA_EXPERT_PROMPT_REPLAN_PAGES - 0: no page hints; 1 (default): read the demoted
//                                experts' host pages at once (WILLNEED); 2: also page
//                                out the promoted experts' host pages (MADV_PAGEOUT)
//   LLAMA_EXPERT_PROMPT_REPLAN_TRACE - 1: log per request which share of the decode
//                                selections the hot sets of their time, the final hot
//                                set, the seed set and the best static set served
//                                (diagnostic)
//   LLAMA_EXPERT_DECODE_REPLAN_INTERVAL - n > 0: instead of the prompt, the small graphs
//                                of the request are counted and the hot set is
//                                replanned after LLAMA_EXPERT_PROMPT_REPLAN_MIN_TOKENS
//                                and then every n tokens (default 0)
//   LLAMA_EXPERT_DECODE_REPLAN_FIRST_MARGIN, LLAMA_EXPERT_DECODE_REPLAN_MARGIN - value
//                                lead a newcomer needs over the resident at the first
//                                and at later decode replans (default 0)
//   LLAMA_EXPERT_DECODE_REPLAN_PAYBACK - c > 0: a later replan needs a lead of at least
//                                c / tokens of the request so far: a longer answer has
//                                better counts and more tokens left to repay a copy
//                                (default 0)
//   LLAMA_EXPERT_DECODE_REPLAN_ASYNC - n > 0: the replan does not wait for its copies. A
//                                thread uploads the new experts while the decode goes
//                                on and the n-th graph after the replan uses them
//                                (default 0)
//   LLAMA_EXPERT_DECODE_REPLAN_KEEP - weight the earlier counts of the request keep at
//                                each replan, 0..1 (default 1)

namespace llama_expert_tier {

// LLAMA_EXPERT_LEND_COMPUTE: the hot stores lend their memory to the compute buffers of graphs above
// LLAMA_EXPERT_TMAX. A context then drops its reserved compute buffers before the tier is fitted.
bool lend_compute_requested();

// the graph this scheduler is about to run writes its compute buffer
void note_compute(ggml_backend_sched_t sched);

// LLAMA_EXPERT_LEND_KV: allocates the tensors of ctx (n_cells KV cells per row) in chunks the tier can use while the
// cells are free. nullptr: not requested or not possible, the caller allocates a plain buffer.
ggml_backend_buffer_t kv_alloc(const void * owner, ggml_context * ctx, ggml_backend_buffer_type_t buft, uint32_t n_cells);
// the next graph or copy reads or writes only cells below n_cells: the tier returns its chunks there first
void kv_use(const void * owner, uint32_t n_cells);
// clears the chunks the tier does not hold; false: the caller clears the whole buffer
bool kv_clear(const void * owner, ggml_backend_buffer_t buf);
void kv_free(const void * owner);

// Mutable tier tensors and count buffers are process-wide and shared by target
// and MTP draft contexts. Hold this guard from graph construction through the
// post-graph synchronization/update so another context cannot publish a new
// LUT or overwrite shared counts concurrently.
class graph_guard {
public:
    graph_guard();
    ~graph_guard();

    graph_guard(const graph_guard &) = delete;
    graph_guard & operator=(const graph_guard &) = delete;

private:
    bool locked_ = false;
};

// Enable the tier for contexts created through common.cpp. Direct libllama
// callers remain stock unless they explicitly set an LLAMA_EXPERT_* control.
void configure_enabled(bool enabled);

// Server processes call this before model/context initialization so internal
// model warm-up graphs are not persisted as real request usage.  CLI/library
// callers retain the legacy context-lifetime collection behavior.
void configure_request_scoped(bool enabled);

// call once after the model tensors are loaded; no-op unless configured by
// common.cpp or an explicit LLAMA_EXPERT_* environment control is present
void init(const llama_model & model);

// LLAMA_EXPERT_LEND_KV_LAYERS: call after init, once the KV cache exists
void init_kv_layers(const llama_model & model);

// changes when a layer enters or leaves the free KV memory: graphs built before have another topology
uint64_t graph_generation();

// lends the memory of fully pinned hot-set layers (and with LLAMA_EXPERT_LEND_PARTIAL of partial
// stores) to the scheduler's prefill expert prefetch
void attach_prefetch_provider(ggml_backend_sched_t sched);

// call before the graph of a ubatch is built or reused: a graph at or below LLAMA_EXPERT_TMAX reads
// the stores, so the lent regions are restored first. LLAMA_EXPERT_LEND_MTP_KEEP=1 (default 0): not for an MTP graph
// that reads no store (the MTP catch-up between two prefill batches)
void begin_ubatch(uint32_t n_tokens, bool mtp);

// call when a scheduler goes away, after its graphs finished
void release_sched(ggml_backend_sched_t sched);

// LLAMA_EXPERT_PROMPT_REPLAN: counts prompt graphs and, before the first smaller graph after them, swaps the hot set
// toward the prompt's routing (synchronizes sched first). Call from the compute path only, after begin_ubatch;
// LLAMA_EXPERT_DECODE_REPLAN_INTERVAL instead replans periodically from small graphs since request_begin().
// may_trigger = false for MTP contexts: only target graphs apply the replan.
void prompt_replan(ggml_backend_sched_t sched, uint32_t n_tokens, bool may_trigger);

// drop-in replacement for ggml_mul_mat_id on MoE expert weights:
// hot part on the GPU via the pinned store, cold part on the CPU via
// ggml_mul_mat_id_cold; falls back to plain ggml_mul_mat_id when the weight
// has no store or the batch is larger than LLAMA_EXPERT_TMAX
ggml_tensor * build_hot_ids(ggml_context * ctx, ggml_tensor * w, ggml_tensor * ids);

ggml_tensor * build_mul_mat_id(
        ggml_context * ctx,
        ggml_tensor * w,
        ggml_tensor * x,
        ggml_tensor * ids,
        ggml_tensor * hot_ids = nullptr);

// consume accumulated expert selection counts, update scores and
// (LLAMA_EXPERT_ADAPT) repin hot slots; call after each ubatch compute
void update();

// Whether the asynchronous graph must be synchronized before update(). The
// explicit static no-sync mode returns false only after strict validation.
bool requires_post_graph_sync();

// Declare the process-wide MTP draft width before target-context creation.
// Warm slots are guarded off for MTP unless the explicit experimental opt-in
// is set. A later MTP context declaration also clears a still-empty/runtime
// warm tier at a context-creation boundary.
void configure_mtp(int mtp_n);

// Mark a server request boundary. Request-granular fixed adaptation publishes
// at most one replacement per layer here, while no graph can observe a partial
// transaction. Warm request-local ages are also reset here when requested.
LLAMA_API void request_begin();

// Mark completion/cancellation of a server request. When request checkpoints
// are enabled, atomically persist learned usage without waiting for process
// exit.
LLAMA_API void request_end();

// Snapshot fixed-tier residency for observational routing traces. The result
// never includes warm slots or pending asynchronous copies.
std::vector<uint8_t> fixed_expert_mask(int il, int n_expert);

// total bytes of routed-expert weight tensors (for dense-fit estimates)
LLAMA_API size_t expert_weight_bytes(const llama_model & model);

// fused cold-expert path for one MoE layer, two calls per layer:
// begin (before the expert matmuls): validates the layer and makes
//   build_mul_mat_id return hot-only results.
//   eligible must be false unless the layer uses separate gate/up tensors,
//   plain silu swiglu, and no expert biases/scales.
// end (after the down matmul, late in node order so the CPU cold op overlaps
//   GPU hot work): returns the cold contribution [embd, n_used, n_tokens]
//   (add it to the down result) or nullptr. x must be the layer input
//   captured before the matmuls.
bool begin_moe_cold(bool eligible,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * ids);

// True only for the explicit asynchronous cold-split experiment. Graph
// builders use it to place the cold branch before the hot branch in node order.
bool cpu_async_enabled();
// build the cold op right after the router so the hot branch can overlap it
bool cold_first_enabled();

// act/beta/linear_beta/gate_up_scale: see ggml_moe_cold_set_act (0: the
// op's default, SiLU for separate gate/up and GELU for a merged tensor)
// swiglu_limit: see ggml_moe_cold_set_swiglu_limit (0: none)
ggml_tensor * end_moe_cold(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * x, ggml_tensor * ids,
        int act = 0, float beta = 0.0f, float linear_beta = 0.0f,
        ggml_tensor * gate_up_scale = nullptr, float swiglu_limit = 0.0f);

// Number of predicted next-layer experts to read ahead, 0 when disabled, the
// tier is inactive, or n_tokens is above LLAMA_EXPERT_PAGE_PREFETCH_MAX_TOKENS
// (default and upper bound: LLAMA_EXPERT_TMAX).
// the prediction may stop at the router logits (F32), the host picks the experts
bool page_prefetch_wants_logits();

int page_prefetch_top_m(int64_t n_tokens);

// CPU op that madvise(WILLNEED)s the cold slabs of the predicted experts
// (predicted_ids [m, n_tokens], I32) in the given expert weights. Place it next
// to the current layer's cold op so both run in one CPU split. Returns nullptr
// when the weights have no tier store or the batch is above LLAMA_EXPERT_TMAX.
ggml_tensor * build_page_prefetch(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * predicted_ids);

// count-only path for batches larger than LLAMA_EXPERT_TMAX (prompt
// harvesting): returns a scalar f32 tensor (add it to the layer output to
// keep the op in the graph) or nullptr
ggml_tensor * build_moe_count(ggml_context * ctx, ggml_tensor * down_w, ggml_tensor * ids);

}
