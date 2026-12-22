#include "llama-expert-tier.h"
#include "llama-direct-upload.h"
#include "llama-expert-pages.h"

#include "llama-expert-adaptation.h"
#include "llama-expert-bw-profile.h"
#include "llama-expert-cache.h"
#include "llama-expert-lookahead.h"
#include "llama-expert-placement.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <map>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <utility>
#include <vector>

// tier status must print at default verbosity; libllama INFO requires -v
#define TIER_LOG(...) fprintf(stderr, __VA_ARGS__)

namespace llama_expert_tier {

enum class warm_admission_mode {
    immediate,
    second_hit,
    frequency,
};

enum class expert_usage_mode {
    cumulative,
    session,
};

enum class adapt_interval {
    request,
    graph,
};

struct store {
    ggml_tensor * w_hot  = nullptr; // [ne0, ne1, n_slots] on GPU, sentinel slot zeroed
    ggml_tensor * lut    = nullptr; // i32 [n_expert] on GPU: expert -> hot slot | sentinel
    ggml_tensor * mask   = nullptr; // i32 [n_expert] on CPU: 1 = cold
    ggml_tensor * counts = nullptr; // i32 [n_expert+1] on CPU: selection stats
    int  il       = -1;
    int  sentinel = 0; // last w_hot channel; cold experts map here
    bool is_down  = false;
    bool counts_wide = false; // last harvest came from a >TMAX (prefill) graph
    bool full     = false; // every expert pinned (static hot set): no cold part at all
    bool away     = false; // LLAMA_EXPERT_LEND_KV_LAYERS: the KV cache uses this memory now, the CPU has the layer
    size_t lend_bytes = SIZE_MAX; // leading bytes of w_hot inside its lend region (LLAMA_EXPERT_LEND_KV: the rest is KV memory)
    size_t own_bytes  = 0;        // LLAMA_EXPERT_LEND_KV: leading bytes of w_hot the tier holds now
};

// per-layer grouping for stats and online repin
struct layer_tier {
    int il       = -1;
    int n_expert = 0;
    int n_slots  = 0; // incl. sentinel slot
    int n_fixed  = 0;
    int sentinel = 0;
    int n_open   = -1; // LLAMA_EXPERT_LEND_KV: slots [0, n_open) have memory now and may be empty, -1 = all slots are fixed
    store * sd = nullptr; // store holding the down weight (counts source)
    std::vector<std::pair<const ggml_tensor *, store *>> ws;
    std::vector<int32_t> slot_expert; // [n_slots], -1 = empty
    std::vector<int32_t> lut_host;    // [n_expert], last published map
    std::vector<float>   score;       // [n_expert], cumulative (LLAMA_EXPERT_DECAY)
    std::vector<uint64_t> cum;        // [n_expert], seed + observations (legacy persistence)
    std::vector<uint64_t> observed;   // [n_expert], observations from this process only
    std::vector<int32_t> dwell;       // [n_slots]
    std::vector<uint32_t> prompt_counts; // [n_expert], prompt selections harvested by update() (replan + stats)
    std::vector<uint32_t> trace_seen; // replan trace: counts already compared with a hot set
    std::vector<uint32_t> replan_seen; // LLAMA_EXPERT_DECODE_REPLAN_KEEP: counts already in replan_use
    std::vector<float>    replan_use;  // counts of the request, older ones weigh less
    std::vector<uint8_t>  seed_resident; // [n_expert], fixed residents before the first replan (trace)
    llama_expert_cache::state warm_cache;
    llama_expert_cache::second_hit_admission warm_admission;
    std::vector<float> warm_frequency;
    std::vector<int32_t> warm_pending;
    bool warm_enabled = false;
    bool warm_maps_dirty = false;
    uint64_t cum_fixed = 0, cum_warm = 0, cum_cold = 0, cum_total = 0, cum_graphs = 0;
    uint64_t warm_promotions = 0, warm_evictions = 0;
    uint64_t warm_to_fixed = 0;
    uint64_t warm_admission_deferrals = 0;
};

static int  g_S        = 16;
static int  g_W        = 0;
static float g_q_star  = 1.0f;
#if defined(__linux__)
static bool moe_file_resolver(const void * addr, int * fd, uint64_t * offset);
#endif
static uint64_t g_resolver_calls = 0;
static uint64_t g_resolver_hits  = 0;
static bool     g_use_fadvise     = false;
static int  g_tmax     = 16;
static bool g_adapt    = false;
static bool g_hot_only = false; // set by build_moe_cold per layer
static bool g_warm_auto = false;
static int  g_warm_auto_max = 4;
static int  g_vram_reserve_mib = 512;
static bool g_warm_reset_request = true;
static warm_admission_mode g_warm_admission = warm_admission_mode::immediate;
static expert_usage_mode g_usage_mode = expert_usage_mode::cumulative;
static adapt_interval g_adapt_interval = adapt_interval::request;
static int  g_warm_admission_window = 8;
static float g_warm_replace_ratio = 1.0f;
static bool g_prefetch_requested = false;
static bool g_prefetch_ready = false;
static bool g_collect_counts = true;
static bool g_timing_enabled = false;
static int  g_cpu_single_row_chunk = 64;
static bool g_cpu_parallel_activation = false;
static bool g_cpu_expert_pipeline = false;
static bool g_cpu_async = false;
static bool g_cold_first = false;
static int  g_cpu_down_prefetch = 0;
static bool g_cpu_reuse_rows = false;
static bool g_cpu_multi_row = false;
static bool g_cpu_fused_gate_up = false;
static int  g_tail_skip = 0;
static bool g_shared_hot_ids = false;
// When true, MUL_MAT_ID results for the hot store carry op_params that tell the
// CUDA MMVQ kernels to skip the zeroed sentinel slot (cold experts) instead of
// loading and computing against zero weights. Default off until measured.
static bool g_skip_sentinel = false;
static int  g_page_prefetch_top_m = 0;
static int  g_page_prefetch_max_tokens = -1; // -1 = LLAMA_EXPERT_TMAX
static bool g_static_no_sync_requested = false;
static bool g_static_no_sync_active = false;
static int  g_prefetch_streams = 1;
static int  g_prefetch_max_inflight = 2;
static int  g_mtp_n = 0;
static bool g_warm_mtp_guarded = false;
static bool g_variable_placement = false;
static bool g_configured_enabled = false;
static bool g_request_scoped = false;
static bool g_request_seen = false;
static bool g_usage_checkpoint_request = true;
static bool g_adapt_cuda_graphs_experimental = false;
static bool g_mutable_disabled_cuda_graphs = false;
// LLAMA_EXPERT_PROMPT_REPLAN: after a prompt, the fixed residents the prompt routed to least give their slots to its
// most-routed cold experts (at most this many per layer, 0 = off). Counted on graphs of at least g_replan_ubatch
// tokens, applied once before the first smaller graph: decode graphs keep their shape and the static no-sync path.
static int      g_replan_max        = 0;
static int      g_replan_min_tokens = 128;
static int      g_replan_ubatch     = 32;
// A positive interval switches from prompt counts to cumulative small-graph counts for this request.
static int      g_replan_decode_interval = 0;
static bool     g_replan_first = true;
static uint64_t g_replan_seen    = 0;    // tokens of small graphs since request_begin()
static float    g_replan_payback = 0.0f; // LLAMA_EXPERT_DECODE_REPLAN_PAYBACK
static float    g_replan_keep    = 1.0f; // LLAMA_EXPERT_DECODE_REPLAN_KEEP
static int      g_replan_async   = 0;    // LLAMA_EXPERT_DECODE_REPLAN_ASYNC: graphs until the new experts are used
static float    g_replan_first_margin = 0.0f;
static float    g_replan_margin = 0.0f;
static uint32_t g_build_n_tokens    = 0; // tokens of the graph being built (begin_ubatch)
static uint64_t g_replan_tokens     = 0; // tokens counted since the last replan
static uint64_t g_replan_runs       = 0;
static uint64_t g_replan_swaps      = 0;
static float    g_replan_seed_weight = 0.0f; // LLAMA_EXPERT_PROMPT_REPLAN_SEED_WEIGHT: weight of the seed/learned score share
static bool     g_replan_trace      = false; // LLAMA_EXPERT_PROMPT_REPLAN_TRACE: decode coverage per request
static int      g_replan_pages      = 1;     // LLAMA_EXPERT_PROMPT_REPLAN_PAGES: 1 read demoted, 2 also page out promoted
static llama_expert_placement::manifest g_placement;
static std::string g_usage_path;

static ggml_context * g_ctx_gpu = nullptr; // owned for process lifetime
static ggml_context * g_ctx_cpu = nullptr;

static std::unordered_map<const ggml_tensor *, store> g_stores;
static std::vector<layer_tier> g_layers;

// Later visits of a looped layer hold views of the first visit's host weights
// (llama_model_loop_views). They share that visit's store: one hot copy and
// one LUT per physical weight.
static const ggml_tensor * tier_canon(const ggml_tensor * w) {
    if (w && w->view_src && w->view_offs == 0 && ggml_nbytes(w) == ggml_nbytes(w->view_src)) {
        return w->view_src;
    }
    return w;
}

// Expert prefetch slots lent from fully pinned layers (LLAMA_EXPERT_LEND_FULL, default 1 with a hot set): a
// prefill (above LLAMA_EXPERT_TMAX) reads the host weights, so the GPU copies of these layers are idle until the
// next decode graph. The scheduler stages its expert uploads there; the tier copies the weights back when the
// scheduler returns the region.
// LLAMA_EXPERT_LEND_PARTIAL=1 (default 0) also cuts the partial stores of a static tier into slot-sized regions of
// adjacent stores, and the scheduler then takes its slots only from these regions (no own slot buffers).
struct lend_region {
    int    il   = -1; // layer of a full-layer region, -1 for a run of partial stores
    char * base = nullptr;
    size_t size = 0;
    ggml_backend_buffer_t buf = nullptr;
    int    slot = -1; // scheduler slot holding it, -1 = free
    ggml_backend_sched_t sched = nullptr; // scheduler holding it
    bool   excluded = false; // a store inside is read by graphs above LLAMA_EXPERT_TMAX: never lent
    int    run  = -1; // regions of one run are adjacent in memory (and in g_lend): a lend may span several
    ggml_backend_buffer_t compute = nullptr; // compute buffer holding it (LLAMA_EXPERT_LEND_COMPUTE)
    bool   dirty = false; // overwritten by a compute buffer, restore pending
    std::vector<std::pair<store *, const ggml_tensor *>> stores; // store, host weight
};
static std::vector<lend_region> g_lend;
static int g_lend_run_next = 0;

// LLAMA_EXPERT_LEND_COMPUTE=1 (default 0, needs LLAMA_EXPERT_LEND_PARTIAL): the compute buffer of a graph above
// LLAMA_EXPERT_TMAX lies in store memory when it does not fit the free device memory, and the stores are written
// back before the next graph that reads them. The tier is then fitted without the prefill's compute buffer and
// holds more slots. LLAMA_EXPERT_LEND_COMPUTE_KEEP_MIB (default 64): free memory an own buffer must leave.
struct compute_lend {
    ggml_backend_buffer_t alias = nullptr; // buffer over the lent run
    ggml_backend_sched_t  sched = nullptr;
    bool written = false; // a graph ran on it
};
static std::vector<compute_lend> g_compute_lends;
typedef ggml_backend_buffer_t (*buffer_alias_fn)(ggml_backend_buffer_t parent, void * base, size_t size);
static buffer_alias_fn g_buffer_alias = nullptr;
static uint64_t g_compute_lend_count = 0;
static ggml_backend_buffer_t g_buf_gpu = nullptr;
static uint64_t g_lend_restores = 0;
static double   g_lend_restore_ms = 0.0;
static bool     g_build_wide = false; // the graph being built has more tokens than LLAMA_EXPERT_TMAX
static bool     g_build_side = false; // an MTP graph at or below TMAX that left the lent memory lent
static bool     g_side_reads = false; // an MTP graph reads a store

// Stats and adaptation count all graphs. A replan on its own counts only the selected graph sizes.
static bool counting_build() {
    const bool count = g_replan_decode_interval > 0 ? g_build_n_tokens <= (uint32_t) g_tmax
                                                  : g_build_n_tokens >= (uint32_t) g_replan_ubatch;
    return g_collect_counts || (g_replan_trace && g_replan_decode_interval == 0) || (g_replan_max > 0 && count);
}

// LLAMA_EXPERT_LEND_KV=1 (default 0): the KV memory above the used cells holds more hot experts. The KV buffer is
// made of chunks, and each hot store is an address range over its own chunks, KV chunks from the end of the context
// and a shared zero chunk for the sentinel slot. All ranges stay mapped, so captured graphs stay valid: when the
// context grows into a chunk, only the LUT and the CPU masks change. The decode replan fills slots that are free again.
struct kv_lease {
    const void *           owner = nullptr; // the KV cache
    ggml_backend_buffer_t  buf   = nullptr;
    std::vector<uint32_t>  first_cell;      // per chunk: the lowest cell it stores
    std::vector<uint8_t>   lent;            // per chunk: 1 = the tier holds it
    uint32_t               n_cells = 0;
    uint32_t               used    = 0;     // cells the current graph needs
    uint32_t               limit   = 0;     // the tier holds exactly the chunks from this cell on
};
struct kv_chunk {
    size_t   chunk;
    uint32_t first_cell;
    int      il;
    store *  s;
};
static kv_lease                          g_kv;
static std::vector<kv_chunk>             g_kv_chunks;    // in the order the stores got them: highest cells first
static size_t                            g_kv_held = 0;  // the tier holds g_kv_chunks[0, g_kv_held)
static const ggml_backend_chunked_i *    g_chunked = nullptr;
static uint32_t                          g_kv_min_cells = 4096; // LLAMA_EXPERT_LEND_KV_MIN_CELLS: never lent
static uint32_t                          g_kv_margin    = 1024; // LLAMA_EXPERT_LEND_KV_MARGIN: free cells kept above the used ones
static int                               g_kv_fill      = 4;    // LLAMA_EXPERT_LEND_KV_FILL: experts per layer and replan
static uint64_t                          g_kv_taken = 0, g_kv_given = 0, g_kv_filled = 0;

// LLAMA_EXPERT_LEND_KV_LAYERS: whole layers in the free KV memory, on top of the pinned ones of LLAMA_EXPERT_HOT_SET.
// Their address ranges stay mapped, but a layer that comes or goes changes the graph (graph_generation).
struct kv_layer {
    int                  il = -1;         // physical layer
    uint32_t             first_cell = 0;  // lowest cell in its chunks
    bool                 resident = false;
    std::vector<size_t>  chunks;          // of the KV buffer
    std::vector<std::pair<store *, const ggml_tensor *>> stores; // store, host weight
};
static std::vector<kv_layer>             g_kv_layers;   // highest cells first
static uint64_t                          g_graph_generation = 0;

static bool lend_partial_requested() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_EXPERT_LEND_PARTIAL");
        return e && atoi(e) != 0;
    }();
    return v;
}

bool lend_compute_requested() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_EXPERT_LEND_COMPUTE");
        return e && atoi(e) != 0 && lend_partial_requested();
    }();
    return v;
}

// LLAMA_EXPERT_HOT_SET: CSV "layer,expert" naming the experts to pin per
// physical layer (static, any count per layer); visits of a looped layer
// share them.
static bool g_hot_set_mode = false;
static std::vector<std::vector<int32_t>> g_hot_set;
static uint64_t g_repins = 0; // hot-set changes since init
static uint64_t g_warm_promotions = 0;
static uint64_t g_warm_evictions  = 0;
static uint64_t g_warm_to_fixed   = 0;
static uint64_t g_warm_admission_deferrals = 0;
static uint64_t g_h2d_copies      = 0;
static uint64_t g_h2d_bytes       = 0;
static int64_t  g_h2d_copy_us     = 0;
static std::string g_model_desc;
static uint64_t g_request_id = 0;
static size_t g_async_layer_cursor = 0;

struct async_copy_job {
    ggml_backend_buffer_t host_buffer = nullptr;
    ggml_backend_event_t event = nullptr;
    void * host_ptr = nullptr;
    size_t capacity = 0;
    bool active = false;
    bool completed = false;
    int layer = -1;
    int slot = -1;
    int expert = -1;
    uint64_t bytes = 0;
    int64_t started_us = 0;
    int64_t completed_us = 0;
};

static ggml_backend_t g_prefetch_backend = nullptr;
static std::vector<async_copy_job> g_async_jobs;
static std::mutex g_async_mutex;
static std::condition_variable g_async_cv;
static std::mutex g_graph_mutex;

graph_guard::graph_guard() {
    if (!g_layers.empty() && requires_post_graph_sync()) {
        g_graph_mutex.lock();
        locked_ = true;
    }
}

graph_guard::~graph_guard() {
    if (locked_) {
        g_graph_mutex.unlock();
    }
}
static std::deque<size_t> g_async_queue;
static std::thread g_async_worker;
static bool g_async_stop = false;

static bool parse_nonnegative_int(const char * value, int & result) {
    if (!value || !value[0]) {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const long parsed = strtol(value, &end, 10);
    if (errno != 0 || !end || *end != '\0' || parsed < 0 || parsed > INT32_MAX) {
        return false;
    }
    result = (int) parsed;
    return true;
}

static bool parse_ascii_float(const char * value, float & result, float minimum, float maximum) {
    if (!value || !value[0]) {
        return false;
    }
    const char * p = value;
    float parsed = 0.0f;
    bool digits = false;
    while (*p >= '0' && *p <= '9') {
        parsed = parsed * 10.0f + (float) (*p - '0');
        digits = true;
        p++;
    }
    if (*p == '.') {
        p++;
        float scale = 0.1f;
        while (*p >= '0' && *p <= '9') {
            parsed += (float) (*p - '0') * scale;
            scale *= 0.1f;
            digits = true;
            p++;
        }
    }
    if (!digits || *p != '\0' || parsed < minimum || parsed > maximum) {
        return false;
    }
    result = parsed;
    return true;
}

static bool parse_bridge_layers(const char * value, std::vector<int> & layers) {
    layers.clear();
    if (!value || !value[0]) return false;
    const char * cursor = value;
    while (*cursor && layers.size() < 4) {
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        char * end = nullptr;
        errno = 0;
        const long parsed = strtol(cursor, &end, 10);
        if (errno || !end || end == cursor || parsed < 0 || parsed > INT32_MAX) return false;
        if (std::find(layers.begin(), layers.end(), (int) parsed) == layers.end()) {
            layers.push_back((int) parsed);
        }
        cursor = end;
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        if (*cursor == '\0') break;
        if (*cursor != ',') return false;
        ++cursor;
        if (*cursor == '\0') return false;
    }
    while (*cursor == ' ' || *cursor == '\t') ++cursor;
    return *cursor == '\0' && !layers.empty();
}

static bool output_env_enabled(const char * name) {
    const char * value = getenv(name);
    return value && value[0] && strcmp(value, "0");
}

static bool warm_mtp_experimental() {
    const char * value = getenv("LLAMA_EXPERT_WARM_MTP_EXPERIMENTAL");
    return value && !strcmp(value, "1");
}

static void warm_invariant_abort(const layer_tier & L, const char * where) {
    std::string error;
    if (L.warm_cache.validate(&error)) {
        if ((int) L.warm_pending.size() != L.warm_cache.n_warm()) {
            error = "pending vector size mismatch";
        }
    }
    if (error.empty()) {
        std::vector<int> pending_occurrences(L.n_expert, 0);
        for (size_t warm_index = 0; warm_index < L.warm_pending.size(); ++warm_index) {
            const int expert = L.warm_pending[warm_index];
            if (expert < 0) {
                continue;
            }
            const int slot = L.warm_cache.n_fixed() + (int) warm_index;
            if (expert >= L.n_expert) {
                error = "pending slot " + std::to_string(slot) + " has invalid expert " + std::to_string(expert);
                break;
            }
            if (++pending_occurrences[expert] != 1) {
                error = "pending expert " + std::to_string(expert) + " is duplicated at slot " + std::to_string(slot);
                break;
            }
            if (L.warm_cache.locate(expert) != llama_expert_cache::location::cold ||
                    L.warm_cache.expert_in_slot(slot) != -1) {
                error = "pending expert " + std::to_string(expert) + " owns non-empty slot " + std::to_string(slot);
                break;
            }
        }
    }
    if (error.empty()) {
        const auto & lut = L.warm_cache.lut();
        if (L.lut_host != lut) {
            error = "published lut/cache mismatch";
        } else if (L.sd && L.sd->mask && L.sd->mask->data) {
            const int32_t * mask = (const int32_t *) L.sd->mask->data;
            for (int expert = 0; expert < L.n_expert; ++expert) {
                const int want = lut[expert] == L.warm_cache.sentinel() ? 1 : 0;
                if (mask[expert] != want) {
                    error = "mask/lut mismatch for expert " + std::to_string(expert);
                    break;
                }
            }
        }
    }
    if (!error.empty()) {
        TIER_LOG("expert_tier: FATAL warm-cache invariant at %s: layer=%d state=%s request=%llu mtp_step=-1\n",
                where, L.il, error.c_str(), (unsigned long long) g_request_id);
        abort();
    }
}

// LLAMA_EXPERT_LEND_PARTIAL: lent store memory holds the scheduler's staged experts; every tier write into a store
// first takes the lent regions back (defined with the lend regions below)
static void reclaim_before_store_write();
static void finish_uploads(bool sync);
static bool lend_verify_requested();
static void verify_all_stores();
static void clear_prompt_counts();
static void trace_decode_coverage();
#if defined(__linux__)
static void prefetch_slab(const void * base, uintptr_t start, uintptr_t end);
#endif

static void upload_warm_maps(layer_tier & L) {
    reclaim_before_store_write();
    const auto & lut = L.warm_cache.lut();
    const int sentinel = L.warm_cache.sentinel();
    for (auto & kv : L.ws) {
        store & st = *kv.second;
        int32_t * mask = (int32_t *) st.mask->data;
        for (int expert = 0; expert < L.n_expert; ++expert) {
            mask[expert] = lut[expert] == sentinel ? 1 : 0;
        }
        ggml_backend_tensor_set(st.lut, lut.data(), 0, L.n_expert*sizeof(int32_t));
    }
    L.lut_host = lut;
    L.warm_maps_dirty = false;
}

static void async_worker_main() {
    while (true) {
        size_t job_index = 0;
        {
            std::unique_lock<std::mutex> lock(g_async_mutex);
            g_async_cv.wait(lock, [] { return g_async_stop || !g_async_queue.empty(); });
            if (g_async_stop && g_async_queue.empty()) {
                return;
            }
            job_index = g_async_queue.front();
            g_async_queue.pop_front();
        }

        // Measure the actual blocking interval per stream. Timestamping when a
        // later job is merely enqueued would double-count time spent behind an
        // earlier copy on the same stream.
        const int64_t wait_started_us = ggml_time_us();
        ggml_backend_event_synchronize(g_async_jobs[job_index].event);

        {
            std::lock_guard<std::mutex> lock(g_async_mutex);
            g_async_jobs[job_index].started_us = wait_started_us;
            g_async_jobs[job_index].completed_us = ggml_time_us();
            g_async_jobs[job_index].completed = true;
        }
    }
}

static void shutdown_async_resources() {
    {
        std::lock_guard<std::mutex> lock(g_async_mutex);
        g_async_stop = true;
    }
    g_async_cv.notify_all();
    if (g_async_worker.joinable()) {
        g_async_worker.join();
    }

    for (auto & job : g_async_jobs) {
        if (job.event) {
            ggml_backend_event_free(job.event);
            job.event = nullptr;
        }
        if (job.host_buffer) {
            ggml_backend_buffer_free(job.host_buffer);
            job.host_buffer = nullptr;
        }
    }
    g_async_jobs.clear();
    g_async_queue.clear();
    if (g_prefetch_backend) {
        ggml_backend_free(g_prefetch_backend);
        g_prefetch_backend = nullptr;
    }
    g_prefetch_ready = false;
}

static bool init_async_resources(ggml_backend_dev_t dev, size_t staging_size) {
    if (!dev || staging_size == 0 || g_prefetch_streams != 1 || g_prefetch_max_inflight <= 0) {
        return false;
    }

    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
        TIER_LOG("expert_tier: async prefetch requires backend async, pinned-host, and event support\n");
        return false;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (!host_buft) {
        TIER_LOG("expert_tier: async prefetch has no device host-buffer type\n");
        return false;
    }

    g_prefetch_backend = ggml_backend_dev_init(dev, nullptr);
    if (!g_prefetch_backend) {
        TIER_LOG("expert_tier: cannot create the async prefetch backend stream\n");
        return false;
    }

    g_async_jobs.resize((size_t) g_prefetch_max_inflight);
    for (auto & job : g_async_jobs) {
        job.host_buffer = ggml_backend_buft_alloc_buffer(host_buft, staging_size);
        job.event = ggml_backend_event_new(dev);
        if (!job.host_buffer || !job.event) {
            TIER_LOG("expert_tier: cannot allocate async prefetch staging/event resources\n");
            shutdown_async_resources();
            return false;
        }
        job.host_ptr = ggml_backend_buffer_get_base(job.host_buffer);
        job.capacity = ggml_backend_buffer_get_size(job.host_buffer);
    }

    g_async_stop = false;
    g_async_worker = std::thread(async_worker_main);
    g_prefetch_ready = true;
    atexit(shutdown_async_resources);
    TIER_LOG("expert_tier: async prefetch ready: streams=1 max_inflight=%d staging=%.2f MiB\n",
            g_prefetch_max_inflight, (double) staging_size/(1024.0*1024.0));
    return true;
}

static int reserve_async_job() {
    std::lock_guard<std::mutex> lock(g_async_mutex);
    for (size_t i = 0; i < g_async_jobs.size(); ++i) {
        if (!g_async_jobs[i].active) {
            g_async_jobs[i].active = true;
            g_async_jobs[i].completed = false;
            g_async_jobs[i].completed_us = 0;
            return (int) i;
        }
    }
    return -1;
}

static bool warm_expert_pending(const layer_tier & L, int expert) {
    return std::find(L.warm_pending.begin(), L.warm_pending.end(), expert) != L.warm_pending.end();
}

static void poll_async_completions() {
    struct completion {
        int layer;
        int slot;
        int expert;
        uint64_t bytes;
        int64_t started_us;
        int64_t completed_us;
    };
    std::vector<completion> completed;

    {
        std::lock_guard<std::mutex> lock(g_async_mutex);
        for (auto & job : g_async_jobs) {
            if (!job.active || !job.completed) {
                continue;
            }
            completed.push_back({job.layer, job.slot, job.expert, job.bytes, job.started_us, job.completed_us});
            job.active = false;
            job.completed = false;
            job.layer = -1;
            job.slot = -1;
            job.expert = -1;
            job.bytes = 0;
        }
    }

    for (const auto & done : completed) {
        if (done.layer < 0 || done.layer >= (int) g_layers.size()) {
            TIER_LOG("expert_tier: FATAL async completion has invalid layer=%d\n", done.layer);
            abort();
        }
        layer_tier & L = g_layers[done.layer];
        const int warm_index = done.slot - L.warm_cache.n_fixed();
        if (warm_index < 0 || warm_index >= (int) L.warm_pending.size() ||
                L.warm_pending[warm_index] != done.expert) {
            TIER_LOG("expert_tier: FATAL async completion mismatch layer=%d expert=%d slot=%d request=%llu\n",
                    done.layer, done.expert, done.slot, (unsigned long long) g_request_id);
            abort();
        }
        try {
            L.warm_cache.bind_ready_warm_slot(done.slot, done.expert);
        } catch (const std::exception & error) {
            TIER_LOG("expert_tier: FATAL async publish layer=%d expert=%d slot=%d: %s\n",
                    done.layer, done.expert, done.slot, error.what());
            abort();
        }
        if (g_warm_admission != warm_admission_mode::immediate) {
            L.warm_admission.mark_resident(done.expert);
        }
        L.warm_pending[warm_index] = -1;
        L.warm_maps_dirty = true;
        g_h2d_copy_us += std::max<int64_t>(0, done.completed_us - done.started_us);
    }
}

static bool schedule_async_copy(layer_tier & L, llama_expert_cache::state & next,
        int expert, const llama_expert_cache::insertion & target) {
    reclaim_before_store_write();
    const int job_index = reserve_async_job();
    if (job_index < 0) {
        return false;
    }

    async_copy_job & job = g_async_jobs[(size_t) job_index];
    size_t staging_offset = 0;
    for (const auto & kv : L.ws) {
        const ggml_tensor * weight = kv.first;
        const size_t slice = ggml_nbytes(weight)/L.n_expert;
        if (staging_offset + slice > job.capacity) {
            TIER_LOG("expert_tier: FATAL async staging overflow layer=%d expert=%d need=%zu capacity=%zu\n",
                    L.il, expert, staging_offset + slice, job.capacity);
            abort();
        }
        memcpy((char *) job.host_ptr + staging_offset, (const char *) weight->data + slice*expert, slice);
        staging_offset += slice;
    }

    next.evict_warm_slot(target.slot);
    const int warm_index = target.slot - next.n_fixed();
    if (warm_index < 0 || warm_index >= (int) L.warm_pending.size() || L.warm_pending[warm_index] >= 0) {
        TIER_LOG("expert_tier: FATAL async reservation layer=%d expert=%d slot=%d\n", L.il, expert, target.slot);
        abort();
    }
    L.warm_pending[warm_index] = expert;

    staging_offset = 0;
    for (const auto & kv : L.ws) {
        const ggml_tensor * weight = kv.first;
        store & st = *kv.second;
        const size_t slice = ggml_nbytes(weight)/L.n_expert;
        ggml_backend_tensor_set_async(g_prefetch_backend, st.w_hot,
                (const char *) job.host_ptr + staging_offset, slice*target.slot, slice);
        staging_offset += slice;
    }
    ggml_backend_event_record(job.event, g_prefetch_backend);

    {
        std::lock_guard<std::mutex> lock(g_async_mutex);
        job.layer = L.il;
        job.slot = target.slot;
        job.expert = expert;
        job.bytes = staging_offset;
        job.started_us = 0;
        g_async_queue.push_back((size_t) job_index);
    }
    g_async_cv.notify_one();

    g_h2d_copies++;
    g_h2d_bytes += staging_offset;
    return true;
}

void configure_mtp(int mtp_n) {
    llama_expert_lookahead::configure_mtp(mtp_n);
    if (mtp_n <= 0) {
        return;
    }
    const bool already_configured = g_mtp_n >= mtp_n;
    g_mtp_n = std::max(g_mtp_n, mtp_n);
    if (g_adapt_interval == adapt_interval::graph) {
        g_adapt_interval = adapt_interval::request;
        TIER_LOG("expert_tier: MTP-%d forces request-boundary adaptation; graph-granular repinning is unsafe across shared target/draft state\n",
                g_mtp_n);
    }
    if (already_configured) {
        return;
    }
    if (g_mtp_n == 2) {
        g_warm_mtp_guarded = false;
        TIER_LOG("expert_tier: warm cache guard disabled for MTP-2; numerical equivalence remains experimental\n");
        return;
    }
    if (warm_mtp_experimental()) {
        TIER_LOG("expert_tier: WARNING experimental warm cache with MTP-%d explicitly enabled; deterministic equivalence is not established\n",
                g_mtp_n);
        return;
    }

    g_warm_mtp_guarded = true;
    if (g_layers.empty()) {
        return;
    }

    // Context creation is a graph-free boundary. Drain dedicated transfers,
    // remove all warm ownership, and restore CPU fallback before an MTP
    // context can share the process-wide tier state.
    if (g_prefetch_ready) {
        shutdown_async_resources();
    }
    for (auto & L : g_layers) {
        if (!L.warm_enabled) {
            continue;
        }
        for (int slot = L.warm_cache.n_fixed(); slot < L.warm_cache.sentinel(); ++slot) {
            L.warm_cache.evict_warm_slot(slot);
        }
        std::fill(L.warm_pending.begin(), L.warm_pending.end(), -1);
        L.lut_host = L.warm_cache.lut();
        upload_warm_maps(L);
        warm_invariant_abort(L, "mtp_guard");
    }
    g_prefetch_requested = false;
    TIER_LOG("expert_tier: warm cache disabled for MTP-%d; set LLAMA_EXPERT_WARM_MTP_EXPERIMENTAL=1 only for controlled diagnostics\n",
            g_mtp_n);
}

// "layer,expert" rows, layer = physical layer; slots follow the file order
static bool parse_hot_set_csv(const std::string & path, int n_layer_phys, int n_expert,
        std::vector<std::vector<int32_t>> & out) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) {
        LLAMA_LOG_ERROR("%s: cannot open hot set '%s'\n", __func__, path.c_str());
        return false;
    }
    out.assign(n_layer_phys, {});
    std::vector<std::vector<bool>> seen(n_layer_phys, std::vector<bool>(n_expert, false));
    char line[256];
    int line_no = 0;
    bool ok = true;
    while (fgets(line, sizeof(line), f)) {
        line_no++;
        if (line[0] == '#' || line[0] == '\n' || strncmp(line, "layer,expert", 12) == 0) {
            continue;
        }
        long long layer = -1, expert = -1;
        if (sscanf(line, "%lld,%lld", &layer, &expert) != 2 || layer < 0 || layer >= n_layer_phys ||
                expert < 0 || expert >= n_expert || seen[layer][expert]) {
            LLAMA_LOG_ERROR("%s: hot set '%s' line %d is invalid or a duplicate\n", __func__, path.c_str(), line_no);
            ok = false;
            break;
        }
        seen[layer][expert] = true;
        out[layer].push_back((int32_t) expert);
    }
    fclose(f);
    return ok;
}

static bool parse_heat_csv(const std::string & path, int n_layer, int n_expert,
        std::vector<std::vector<std::pair<int64_t, int32_t>>> & heat) {
    std::ifstream in(path);
    if (!in) {
        LLAMA_LOG_ERROR("%s: cannot open heat csv '%s'\n", __func__, path.c_str());
        return false;
    }
    heat.assign(n_layer, {});
    std::vector<std::vector<bool>> seen(n_layer, std::vector<bool>(n_expert, false));
    std::string line;
    if (!std::getline(in, line)) {
        LLAMA_LOG_ERROR("%s: heat csv '%s' is empty\n", __func__, path.c_str());
        return false;
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    if (line != "layer,expert,count") {
        LLAMA_LOG_ERROR("%s: heat csv '%s' has invalid header '%s'\n", __func__, path.c_str(), line.c_str());
        return false;
    }
    int line_no = 1;
    while (std::getline(in, line)) {
        line_no++;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' has an empty row at line %d\n", __func__, path.c_str(), line_no);
            return false;
        }
        if (line.back() == ',') {
            LLAMA_LOG_ERROR("%s: heat csv '%s' has an empty trailing column at line %d\n", __func__, path.c_str(), line_no);
            return false;
        }
        std::stringstream ss(line);
        std::string tok;
        std::vector<int64_t> vals;
        try {
            while (std::getline(ss, tok, ',')) {
                size_t used = 0;
                const int64_t value = std::stoll(tok, &used);
                if (used != tok.size()) {
                    throw std::invalid_argument("trailing characters");
                }
                vals.push_back(value);
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' has an invalid integer at line %d: %s\n", __func__, path.c_str(), line_no, e.what());
            return false;
        }
        if (vals.size() != 3) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' line %d has %zu columns, expected 3\n", __func__, path.c_str(), line_no, vals.size());
            return false;
        }
        if (vals[0] < 0 || vals[0] >= n_layer) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' line %d has layer %lld outside [0, %d)\n", __func__, path.c_str(), line_no, (long long) vals[0], n_layer);
            return false;
        }
        const int il = (int) vals[0];
        if (vals[1] < 0 || vals[1] >= n_expert) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' line %d has expert %lld outside [0, %d)\n", __func__, path.c_str(), line_no, (long long) vals[1], n_expert);
            return false;
        }
        const int expert = (int) vals[1];
        if (vals[2] < 0) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' line %d has negative count %lld\n", __func__, path.c_str(), line_no, (long long) vals[2]);
            return false;
        }
        if (seen[il][expert]) {
            LLAMA_LOG_ERROR("%s: heat csv '%s' line %d duplicates layer %d expert %d\n", __func__, path.c_str(), line_no, il, expert);
            return false;
        }
        seen[il][expert] = true;
        heat[il].emplace_back(vals[2], (int32_t) expert);
    }
    return true;
}

static void copy_expert_to_slot(const layer_tier & L, int expert, int slot) {
    reclaim_before_store_write();
    const int64_t started = ggml_time_us();
    uint64_t copied = 0;
    for (const auto & kv : L.ws) {
        const ggml_tensor * w = kv.first;
        store & st = *kv.second;
        const size_t slice = ggml_nbytes(w)/L.n_expert;
        ggml_backend_tensor_set(st.w_hot, (const char *) w->data + slice*expert, slice*slot, slice);
        copied += slice;
    }
    g_h2d_copies++;
    g_h2d_bytes += copied;
    g_h2d_copy_us += ggml_time_us() - started;
}

// Warm-cache updates are graph-granular: all counts from one completed graph
// are classified against one stable LUT. Up to W highest-frequency cold
// experts from that graph are admitted, and a newly written slot is protected
// from being replaced again in the same transaction.
static bool maybe_repin_warm_fixed(layer_tier & L, llama_expert_cache::state & next) {
    if (!g_adapt) {
        return false;
    }

    int fixed_slot = -1;
    float fixed_score = FLT_MAX;
    for (int slot = 0; slot < next.n_fixed(); ++slot) {
        const int expert = next.expert_in_slot(slot);
        const float score = expert < 0 ? 0.0f : L.score[expert];
        if (score < fixed_score) {
            fixed_score = score;
            fixed_slot = slot;
        }
    }

    int candidate = -1;
    float candidate_score = 0.0f;
    for (int expert = 0; expert < L.n_expert; ++expert) {
        if (next.locate(expert) != llama_expert_cache::location::fixed &&
                !warm_expert_pending(L, expert) && L.score[expert] > candidate_score) {
            candidate_score = L.score[expert];
            candidate = expert;
        }
    }

    if (fixed_slot < 0 || candidate < 0) {
        return false;
    }

    const int incumbent = next.expert_in_slot(fixed_slot);
    if (incumbent >= 0 && (L.dwell[fixed_slot] < 32 || candidate_score <= 1.5f*fixed_score)) {
        return false;
    }

    const bool from_warm = next.locate(candidate) == llama_expert_cache::location::warm;
    copy_expert_to_slot(L, candidate, fixed_slot);
    next.replace_fixed(fixed_slot, candidate);
    if (g_warm_admission != warm_admission_mode::immediate) {
        L.warm_admission.mark_resident(candidate);
    }
    L.dwell[fixed_slot] = 0;
    g_repins++;
    if (from_warm) {
        L.warm_to_fixed++;
        g_warm_to_fixed++;
    }
    return true;
}

static bool maybe_update_warm(layer_tier & L, bool allow_fixed_repin) {
    if (!L.sd || !L.sd->counts->data) {
        return false;
    }
    int32_t * cnt = (int32_t *) L.sd->counts->data;
    const int n = L.n_expert;
    if (cnt[n] == 0) {
        return false;
    }

    int32_t peak = 0;
    for (int expert = 0; expert < n; ++expert) {
        if (cnt[expert] > peak) {
            peak = cnt[expert];
        }
    }
    const bool admit_graph = !L.sd->counts_wide && warm_admit_from_counts(peak, g_tmax);
    L.sd->counts_wide = false;

    static const float decay = [] {
        const char * e = getenv("LLAMA_EXPERT_DECAY");
        return e ? (float) atof(e) : 1.0f;
    }();

    const bool use_probation = g_warm_admission != warm_admission_mode::immediate;
    const bool use_frequency = g_warm_admission == warm_admission_mode::frequency;
    if (use_probation && admit_graph) {
        L.warm_admission.next_epoch();
    }
    const float frequency_decay = use_frequency ? powf(0.5f, 1.0f/(float) g_warm_admission_window) : 0.0f;

    std::vector<std::pair<int32_t, int>> cold_selected;
    for (int expert = 0; expert < n; ++expert) {
        const int32_t selected = cnt[expert];
        if (use_frequency && admit_graph) {
            L.warm_frequency[expert] = L.warm_frequency[expert]*frequency_decay + (float) selected;
        }
        L.score[expert] = L.score[expert]*decay + (float) selected;
        L.cum[expert] += (uint64_t) selected;
        L.observed[expert] += (uint64_t) selected;
        if (selected > 0) {
            const int slot = L.lut_host[expert];
            if (slot == L.sentinel) {
                L.cum_cold += (uint64_t) selected;
            } else if (slot < L.n_fixed) {
                L.cum_fixed += (uint64_t) selected;
            } else {
                L.cum_warm += (uint64_t) selected;
            }
            switch (L.warm_cache.locate(expert)) {
                case llama_expert_cache::location::fixed:
                    if (use_probation && admit_graph) {
                        L.warm_admission.mark_resident(expert);
                    }
                    break;
                case llama_expert_cache::location::warm:
                    if (admit_graph) {
                        L.warm_cache.touch_warm(expert);
                    }
                    if (use_probation && admit_graph) {
                        L.warm_admission.mark_resident(expert);
                    }
                    break;
                case llama_expert_cache::location::cold:
                    if (!admit_graph) {
                        break;
                    }
                    if ((!use_probation || L.warm_admission.record_miss(expert)) &&
                            !warm_expert_pending(L, expert)) {
                        cold_selected.emplace_back(selected, expert);
                    } else {
                        L.warm_admission_deferrals++;
                        g_warm_admission_deferrals++;
                    }
                    break;
            }
        }
        cnt[expert] = 0;
    }
    L.cum_total += (uint64_t) cnt[n];
    L.cum_graphs++;
    cnt[n] = 0;

    llama_expert_cache::state next = L.warm_cache;
    bool maps_changed = false;

    if (g_adapt) {
        for (int slot = 0; slot < next.n_fixed(); ++slot) {
            L.dwell[slot]++;
        }
    }
    if (allow_fixed_repin && maybe_repin_warm_fixed(L, next)) {
        maps_changed = true;
    }

    if (g_warm_mtp_guarded) {
        if (maps_changed) {
            L.warm_cache = std::move(next);
            L.warm_maps_dirty = true;
        }
        return true;
    }

    std::sort(cold_selected.begin(), cold_selected.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) {
            return a.first > b.first;
        }
        return a.second < b.second;
    });

    std::vector<bool> protected_slots(next.n_slots(), false);
    for (size_t warm_index = 0; warm_index < L.warm_pending.size(); ++warm_index) {
        if (L.warm_pending[warm_index] >= 0) {
            protected_slots[(size_t) next.n_fixed() + warm_index] = true;
        }
    }
    const int budget = warm_admit_budget((int) cold_selected.size(), next.n_warm(), g_q_star);
    int admitted = 0;
    for (const auto & selected : cold_selected) {
        if (admitted >= budget) {
            L.warm_admission_deferrals++;
            g_warm_admission_deferrals++;
            continue;
        }
        if (next.locate(selected.second) != llama_expert_cache::location::cold) {
            continue;
        }
        const auto target = next.insertion_target(protected_slots);
        if (!target) {
            continue;
        }
        if (use_frequency) {
            if (target.evicted >= 0 &&
                    L.warm_frequency[selected.second] <=
                        g_warm_replace_ratio * L.warm_frequency[target.evicted]) {
                L.warm_admission_deferrals++;
                g_warm_admission_deferrals++;
                continue;
            }
        }
        if (g_prefetch_ready) {
            if (!schedule_async_copy(L, next, selected.second, target)) {
                break;
            }
            protected_slots[target.slot] = true;
            L.warm_promotions++;
            g_warm_promotions++;
            if (target.evicted >= 0) {
                L.warm_evictions++;
                g_warm_evictions++;
            }
            admitted++;
            maps_changed = true;
            continue;
        }
        const auto inserted = next.insert_warm(selected.second, protected_slots);
        if (!inserted) {
            continue;
        }
        copy_expert_to_slot(L, selected.second, inserted.slot);
        if (use_probation) {
            L.warm_admission.mark_resident(selected.second);
        }
        protected_slots[inserted.slot] = true;
        L.warm_promotions++;
        g_warm_promotions++;
        if (inserted.evicted >= 0) {
            L.warm_evictions++;
            g_warm_evictions++;
        }
        admitted++;
        maps_changed = true;
    }

    if (maps_changed) {
        L.warm_cache = std::move(next);
        L.warm_maps_dirty = true;
    }
    return true;
}

static void fixed_invariant_abort(const layer_tier & L, const char * where) {
    auto fail = [&](int expert, int slot, const char * reason) {
        TIER_LOG("expert_tier: FATAL fixed invariant at %s layer=%d expert=%d slot=%d sentinel=%d request=%llu mtp=%d: %s\n",
                where, L.il, expert, slot, L.sentinel, (unsigned long long) g_request_id, g_mtp_n, reason);
        abort();
    };

    if (L.sentinel < 0 || L.sentinel >= L.n_slots || L.sentinel != L.n_slots - 1 ||
            L.slot_expert.size() != (size_t) L.n_slots || L.lut_host.size() != (size_t) L.n_expert) {
        fail(-1, L.sentinel, "invalid slot or sentinel dimensions");
    }
    if (L.slot_expert[L.sentinel] != -1) {
        fail(L.slot_expert[L.sentinel], L.sentinel, "sentinel owns an expert");
    }

    std::vector<int> seen(L.n_expert, 0);
    for (int slot = 0; slot < L.sentinel; ++slot) {
        const int expert = L.slot_expert[slot];
        if (expert < 0 && (L.n_open >= 0 || g_replan_async > 0)) {
            continue; // no memory now, or not filled yet
        }
        if (expert < 0 || expert >= L.n_expert || (L.n_open >= 0 && slot >= L.n_open)) {
            fail(expert, slot, "fixed slot has no valid expert");
        }
        if (++seen[expert] != 1) {
            fail(expert, slot, "expert appears in more than one fixed slot");
        }
        if (L.lut_host[expert] != slot) {
            fail(expert, slot, "slot owner disagrees with LUT");
        }
    }

    for (int expert = 0; expert < L.n_expert; ++expert) {
        const int slot = L.lut_host[expert];
        if (slot < 0 || slot > L.sentinel) {
            fail(expert, slot, "LUT points outside fixed/sentinel range");
        }
        if (slot < L.sentinel && L.slot_expert[slot] != expert) {
            fail(expert, slot, "LUT owner disagrees with fixed slot");
        }
        for (const auto & kv : L.ws) {
            const int32_t * mask = (const int32_t *) kv.second->mask->data;
            const int expected = slot == L.sentinel ? 1 : 0;
            if (!mask || mask[expert] != expected) {
                fail(expert, slot, "CPU mask disagrees with LUT");
            }
        }
    }
}

// Counts are written by the fused cold/count op and consumed only after the
// guarded scheduler barrier. Harvesting never changes GPU ownership.
static void harvest_fixed_counts(layer_tier & L) {
    if (!L.sd || !L.sd->counts->data) {
        return;
    }
    int32_t * cnt = (int32_t *) L.sd->counts->data;
    const int n = L.n_expert;
    if (cnt[n] == 0) {
        return; // no compute since last visit
    }
    const int32_t * mask = (const int32_t *) L.sd->mask->data;

    static const float decay = [] {
        const char * e = getenv("LLAMA_EXPERT_DECAY");
        return e ? (float) atof(e) : 1.0f;
    }();

    if (g_replan_max > 0 && g_replan_tokens > 0 && (g_replan_decode_interval == 0 || g_build_n_tokens <= (uint32_t) g_tmax)) {
        L.prompt_counts.resize(n, 0);
        for (int e = 0; e < n; e++) {
            L.prompt_counts[e] += (uint32_t) std::max<int32_t>(0, cnt[e]);
        }
    }

    for (int e = 0; e < n; e++) {
        L.score[e] = L.score[e]*decay + (float) cnt[e];
        L.cum[e]  += (uint64_t) cnt[e];
        L.observed[e] += (uint64_t) cnt[e];
        if (mask[e]) {
            L.cum_cold += (uint64_t) cnt[e];
        }
        cnt[e] = 0;
    }
    L.cum_total += (uint64_t) cnt[n];
    L.cum_graphs++;
    cnt[n] = 0;

    if (!g_adapt) {
        return;
    }

    for (int slot = 0; slot < L.sentinel; ++slot) {
        L.dwell[slot]++;
    }
}

// Publish one replacement as a transaction: copy all weights first, then
// publish every LUT/mask, and commit host ownership last.
static bool maybe_repin_fixed(layer_tier & L) {
    if (!g_adapt) {
        return false;
    }

    llama_expert_adaptation::decision selected;
    try {
        selected = llama_expert_adaptation::select_fixed_repin(
                L.slot_expert, L.lut_host, L.score, L.dwell, L.sentinel);
    } catch (const std::exception & error) {
        TIER_LOG("expert_tier: FATAL adaptation policy layer=%d request=%llu mtp=%d: %s\n",
                L.il, (unsigned long long) g_request_id, g_mtp_n, error.what());
        abort();
    }
    if (!selected) {
        return false;
    }

    std::vector<int32_t> next_lut = L.lut_host;
    std::vector<int32_t> next_slots = L.slot_expert;
    next_lut[selected.replacement] = selected.slot;
    if (selected.incumbent >= 0) {
        next_lut[selected.incumbent] = L.sentinel;
    }
    next_slots[selected.slot] = selected.replacement;

    reclaim_before_store_write();
    for (auto & kv : L.ws) {
        const ggml_tensor * w = kv.first;
        store & st = *kv.second;
        const size_t slice = ggml_nbytes(w)/L.n_expert;
        if (slice != w->nb[2] || slice != st.w_hot->nb[2]) {
            TIER_LOG("expert_tier: FATAL non-contiguous expert slice layer=%d tensor=%s slice=%zu source_stride=%zu hot_stride=%zu\n",
                    L.il, w->name, slice, w->nb[2], st.w_hot->nb[2]);
            abort();
        }
        ggml_backend_tensor_set(st.w_hot,
                (const char *) w->data + slice*selected.replacement,
                slice*selected.slot, slice);
    }

    std::vector<int32_t> next_mask(L.n_expert, 1);
    for (int expert = 0; expert < L.n_expert; ++expert) {
        next_mask[expert] = next_lut[expert] == L.sentinel ? 1 : 0;
    }
    for (auto & kv : L.ws) {
        store & st = *kv.second;
        ggml_backend_tensor_set(st.lut, next_lut.data(), 0, L.n_expert*sizeof(int32_t));
        ggml_backend_tensor_set(st.mask, next_mask.data(), 0, L.n_expert*sizeof(int32_t));
    }

    L.lut_host = std::move(next_lut);
    L.slot_expert = std::move(next_slots);
    L.dwell[selected.slot] = 0;
    g_repins++;
    fixed_invariant_abort(L, "repin");
    return true;
}

static void write_json_string(FILE * f, const std::string & value) {
    fputc('"', f);
    for (unsigned char c : value) {
        switch (c) {
            case '"': fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\b': fputs("\\b", f); break;
            case '\f': fputs("\\f", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            default:
                if (c < 0x20) {
                    fprintf(f, "\\u%04x", c);
                } else {
                    fputc(c, f);
                }
                break;
        }
    }
    fputc('"', f);
}

static bool write_usage_profile_atomic() {
    if (g_usage_path.empty()) {
        return false;
    }

    const std::string temporary = g_usage_path + ".tmp." + std::to_string(ggml_time_us());
    FILE * f = fopen(temporary.c_str(), "w");
    if (!f) {
        TIER_LOG("expert_tier: cannot open usage checkpoint '%s': %s\n",
                temporary.c_str(), strerror(errno));
        return false;
    }

    fprintf(f, "layer,expert,count\n");
    for (const auto & L : g_layers) {
        const auto & usage = g_usage_mode == expert_usage_mode::session ? L.observed : L.cum;
        for (int expert = 0; expert < (int) usage.size(); ++expert) {
            if (usage[expert] > 0) {
                fprintf(f, "%d,%d,%llu\n", L.il, expert, (unsigned long long) usage[expert]);
            }
        }
    }

    const bool write_ok = fflush(f) == 0 && !ferror(f);
    const int close_result = fclose(f);
    if (!write_ok || close_result != 0) {
        const int saved_errno = errno;
        std::remove(temporary.c_str());
        TIER_LOG("expert_tier: failed to finish usage checkpoint '%s': %s\n",
                temporary.c_str(), strerror(saved_errno));
        return false;
    }
    if (std::rename(temporary.c_str(), g_usage_path.c_str()) != 0) {
        const int saved_errno = errno;
        std::remove(temporary.c_str());
        TIER_LOG("expert_tier: cannot publish usage checkpoint '%s': %s\n",
                g_usage_path.c_str(), strerror(saved_errno));
        return false;
    }
    return true;
}

static void dump_stats() {
    if (getenv("LLAMA_EXPERT_FAULT_STATS")) {
        uint64_t checked = 0;
        uint64_t missing = 0;
        uint64_t wait_us = 0;
        ggml_cpu_expert_fault_stats(&checked, &missing, &wait_us);
        TIER_LOG("expert_tier: slab faults %llu missing of %llu checked (%.2f%%), fault wait %.1f ms (thread sum)\n",
                (unsigned long long) missing, (unsigned long long) checked,
                checked ? 100.0*(double) missing/(double) checked : 0.0, (double) wait_us/1000.0);
    }
    if (g_resolver_calls > 0) {
        TIER_LOG("expert_tier: file resolver hits %llu of %llu calls\n",
                (unsigned long long) g_resolver_hits, (unsigned long long) g_resolver_calls);
    }
    if (g_tail_skip > 0) {
        uint64_t skipped = 0;
        uint64_t cold = 0;
        ggml_cpu_moe_tail_skip_stats(&skipped, &cold);
        TIER_LOG("expert_tier: tail skip %llu of %llu cold expert slots (%.1f%%)\n",
                (unsigned long long) skipped, (unsigned long long) cold,
                cold ? 100.0*(double) skipped/(double) cold : 0.0);
    }
    if (g_cpu_async) {
        uint64_t jobs = 0;
        uint64_t wait_us = 0;
        ggml_cpu_moe_async_stats_get(&jobs, &wait_us);
        TIER_LOG("expert_tier: CPU async cold jobs %llu join_wait_ms %.3f\n",
                (unsigned long long) jobs, (double) wait_us/1000.0);
    }
    if (output_env_enabled("LLAMA_EXPERT_STATS")) {
        const char * p = getenv("LLAMA_EXPERT_STATS");
        FILE * f = strcmp(p, "1") ? fopen(p, "w") : stderr;
        if (f) {
            fprintf(f, "expert_tier: repins %llu\n", (unsigned long long) g_repins);
            if (!g_lend.empty()) {
                fprintf(f, "expert_tier: %zu lent regions, %llu restores, %.1f ms, %llu compute buffers\n", g_lend.size(),
                        (unsigned long long) g_lend_restores, g_lend_restore_ms, (unsigned long long) g_compute_lend_count);
            }
            fprintf(f, "expert_tier: warm_admissions %llu warm_evictions %llu warm_to_fixed %llu h2d_copies %llu h2d_bytes %llu h2d_ms %.3f\n",
                    (unsigned long long) g_warm_promotions, (unsigned long long) g_warm_evictions,
                    (unsigned long long) g_warm_to_fixed, (unsigned long long) g_h2d_copies,
                    (unsigned long long) g_h2d_bytes, (double) g_h2d_copy_us/1000.0);
            fprintf(f, "expert_tier: warm_admission_deferrals %llu\n",
                    (unsigned long long) g_warm_admission_deferrals);
            for (const auto & L : g_layers) {
                if (L.ws.empty() || L.cum_total == 0) {
                    continue;
                }
                if (L.warm_enabled) {
                    fprintf(f, "layer %2d: fixed %llu warm %llu cold %llu / %llu (%.1f%%) graphs %llu warm_admissions %llu evictions %llu warm_to_fixed %llu\n",
                            L.il, (unsigned long long) L.cum_fixed, (unsigned long long) L.cum_warm,
                            (unsigned long long) L.cum_cold, (unsigned long long) L.cum_total,
                            100.0*(double) L.cum_cold/(double) L.cum_total,
                            (unsigned long long) L.cum_graphs, (unsigned long long) L.warm_promotions,
                            (unsigned long long) L.warm_evictions, (unsigned long long) L.warm_to_fixed);
                } else {
                    fprintf(f, "layer %2d: cold %llu / %llu (%.1f%%) graphs %llu\n", L.il,
                            (unsigned long long) L.cum_cold, (unsigned long long) L.cum_total,
                            100.0*(double) L.cum_cold/(double) L.cum_total,
                            (unsigned long long) L.cum_graphs);
                }
                if (g_timing_enabled) {
                    uint64_t runs = 0;
                    uint64_t wall_us = 0;
                    uint64_t gate_up_us = 0;
                    uint64_t activation_us = 0;
                    uint64_t down_us = 0;
                    ggml_cpu_moe_profile_get(L.il, &runs, &wall_us);
                    ggml_cpu_moe_profile_get_phases(L.il, &gate_up_us, &activation_us, &down_us);
                    fprintf(f, "layer %2d: cpu_cold_ms %.3f cpu_gate_up_ms %.3f cpu_activation_ms %.3f cpu_down_ms %.3f cpu_cold_runs %llu\n", L.il,
                            (double) wall_us/1000.0, (double) gate_up_us/1000.0,
                            (double) activation_us/1000.0, (double) down_us/1000.0,
                            (unsigned long long) runs);
                }
            }
            // invariant: mask agrees with lut, slot<->expert bijection holds
            for (const auto & L : g_layers) {
                if (!L.sd) {
                    continue;
                }
                if (L.warm_enabled) {
                    warm_invariant_abort(L, "stats");
                    continue;
                }
                const int32_t * m = (const int32_t *) L.sd->mask->data;
                int bad = 0;
                for (int e = 0; e < L.n_expert; e++) {
                    const int want = (L.lut_host[e] == L.sentinel) ? 1 : 0;
                    if (m[e] != want) {
                        bad++;
                    }
                }
                for (int s = 0; s < L.n_slots; s++) {
                    if (s == L.sentinel || L.slot_expert[s] < 0) {
                        continue;
                    }
                    if (L.lut_host[L.slot_expert[s]] != s) {
                        bad++;
                    }
                }
                if (bad) {
                    fprintf(f, "layer %2d: INVARIANT VIOLATIONS %d\n", L.il, bad);
                }
            }
            if (f != stderr) {
                fclose(f);
            }
        }
    }
    if (!g_usage_path.empty()) {
        write_usage_profile_atomic();
    }
    if (output_env_enabled("LLAMA_EXPERT_STATS_JSON")) {
        const char * p = getenv("LLAMA_EXPERT_STATS_JSON");
        FILE * f = fopen(p, "w");
        if (!f) {
            TIER_LOG("expert_tier: cannot write JSON stats '%s': %s\n", p, strerror(errno));
            return;
        }
        uint64_t selected_total = 0;
        uint64_t fixed_hits = 0;
        uint64_t warm_hits = 0;
        uint64_t cold_hits = 0;
        uint64_t cpu_cold_us = 0;
        uint64_t cpu_gate_up_us = 0;
        uint64_t cpu_activation_us = 0;
        uint64_t cpu_down_us = 0;
        uint64_t cpu_async_jobs = 0;
        uint64_t cpu_async_wait_us = 0;
        ggml_cpu_moe_async_stats_get(&cpu_async_jobs, &cpu_async_wait_us);
        int hot_slots_total = 0;
        int hot_slots_min = INT32_MAX;
        int hot_slots_max = 0;
        for (const auto & L : g_layers) {
            if (L.ws.empty()) {
                continue;
            }
            selected_total += L.cum_total;
            fixed_hits += L.warm_enabled ? L.cum_fixed : L.cum_total - L.cum_cold;
            warm_hits += L.cum_warm;
            cold_hits += L.cum_cold;
            uint64_t runs = 0;
            uint64_t wall_us = 0;
            ggml_cpu_moe_profile_get(L.il, &runs, &wall_us);
            cpu_cold_us += wall_us;
            uint64_t gate_up_us = 0;
            uint64_t activation_us = 0;
            uint64_t down_us = 0;
            ggml_cpu_moe_profile_get_phases(L.il, &gate_up_us, &activation_us, &down_us);
            cpu_gate_up_us += gate_up_us;
            cpu_activation_us += activation_us;
            cpu_down_us += down_us;
            hot_slots_total += L.n_fixed;
            hot_slots_min = std::min(hot_slots_min, L.n_fixed);
            hot_slots_max = std::max(hot_slots_max, L.n_fixed);
        }
        if (hot_slots_min == INT32_MAX) {
            hot_slots_min = 0;
        }
        fputs("{\n  \"model\": ", f);
        write_json_string(f, g_model_desc);
        fprintf(f,
                ",\n  \"context\": 0,\n  \"mtp_n\": %d,\n  \"timing_enabled\": %s,\n  \"layers\": [",
                g_mtp_n, g_timing_enabled ? "true" : "false");
        bool first = true;
        for (const auto & L : g_layers) {
            if (L.ws.empty()) {
                continue;
            }
            uint64_t cpu_cold_runs = 0;
            uint64_t layer_cpu_cold_us = 0;
            uint64_t layer_gate_up_us = 0;
            uint64_t layer_activation_us = 0;
            uint64_t layer_down_us = 0;
            ggml_cpu_moe_profile_get(L.il, &cpu_cold_runs, &layer_cpu_cold_us);
            ggml_cpu_moe_profile_get_phases(L.il, &layer_gate_up_us, &layer_activation_us, &layer_down_us);
            fprintf(f, "%s\n    {\"layer\": %d, \"fixed_slots\": %d, \"selected_total\": %llu, \"hot_hits\": %llu, \"warm_hits\": %llu, \"cold_hits\": %llu, \"warm_promotions\": %llu, \"warm_evictions\": %llu, \"cpu_cold_runs\": %llu, \"cpu_cold_ms\": %.3f, \"cpu_gate_up_ms\": %.3f, \"cpu_activation_ms\": %.3f, \"cpu_down_ms\": %.3f}",
                    first ? "" : ",", L.il, L.n_fixed, (unsigned long long) L.cum_total,
                    (unsigned long long) (L.warm_enabled ? L.cum_fixed : L.cum_total - L.cum_cold),
                    (unsigned long long) L.cum_warm, (unsigned long long) L.cum_cold,
                    (unsigned long long) L.warm_promotions, (unsigned long long) L.warm_evictions,
                    (unsigned long long) cpu_cold_runs, (double) layer_cpu_cold_us/1000.0,
                    (double) layer_gate_up_us/1000.0, (double) layer_activation_us/1000.0,
                    (double) layer_down_us/1000.0);
            first = false;
        }
        fprintf(f,
                "\n  ],\n"
                "  \"hot_slots_per_layer\": %d,\n"
                "  \"hot_slots_total\": %d,\n"
                "  \"hot_slots_min\": %d,\n"
                "  \"hot_slots_max\": %d,\n"
                "  \"warm_slots_per_layer\": %d,\n"
                "  \"warm_replace_ratio\": %.3f,\n"
                "  \"cpu_single_row_chunk\": %d,\n"
                "  \"cpu_parallel_activation\": %s,\n"
                "  \"cpu_down_prefetch\": %d,\n"
                "  \"cpu_reuse_rows\": %s,\n"
                "  \"cpu_multi_row\": %s,\n"
                "  \"cpu_async\": %s,\n"
                "  \"cpu_async_jobs\": %llu,\n"
                "  \"cpu_async_wait_ms\": %.3f,\n"
                "  \"selected_total\": %llu,\n"
                "  \"hot_hits\": %llu,\n"
                "  \"warm_hits\": %llu,\n"
                "  \"cold_hits\": %llu,\n"
                "  \"repins\": %llu,\n"
                "  \"warm_promotions\": %llu,\n"
                "  \"warm_evictions\": %llu,\n"
                "  \"warm_admission_deferrals\": %llu,\n"
                "  \"h2d_copies\": %llu,\n"
                "  \"h2d_bytes\": %llu,\n"
                "  \"h2d_copy_ms\": %.3f,\n"
                "  \"cpu_expert_ms\": %.3f,\n"
                "  \"cpu_gate_up_ms\": %.3f,\n"
                "  \"cpu_activation_ms\": %.3f,\n"
                "  \"cpu_down_ms\": %.3f,\n"
                "  \"gpu_expert_ms\": 0.0,\n"
                "  \"sync_wait_ms\": 0.0,\n"
                "  \"decode_tokens\": 0,\n"
                "  \"decode_tokens_per_second\": 0.0\n"
                "}\n",
                g_variable_placement ? -1 : g_S, hot_slots_total, hot_slots_min, hot_slots_max,
                g_W, g_warm_replace_ratio, g_cpu_single_row_chunk, g_cpu_parallel_activation ? "true" : "false",
                g_cpu_down_prefetch, g_cpu_reuse_rows ? "true" : "false",
                g_cpu_multi_row ? "true" : "false",
                g_cpu_async ? "true" : "false", (unsigned long long) cpu_async_jobs,
                (double) cpu_async_wait_us/1000.0,
                (unsigned long long) selected_total, (unsigned long long) fixed_hits,
                (unsigned long long) warm_hits, (unsigned long long) cold_hits,
                (unsigned long long) g_repins, (unsigned long long) g_warm_promotions,
                (unsigned long long) g_warm_evictions, (unsigned long long) g_warm_admission_deferrals,
                (unsigned long long) g_h2d_copies,
                (unsigned long long) g_h2d_bytes, (double) g_h2d_copy_us/1000.0,
                (double) cpu_cold_us/1000.0, (double) cpu_gate_up_us/1000.0,
                (double) cpu_activation_us/1000.0, (double) cpu_down_us/1000.0);
        fclose(f);
    }
}

static void discard_pre_request_counts() {
    uint64_t discarded = 0;
    for (auto & L : g_layers) {
        if (!L.sd || !L.sd->counts->data) {
            continue;
        }
        int32_t * cnt = (int32_t *) L.sd->counts->data;
        discarded += (uint64_t) std::max<int32_t>(0, cnt[L.n_expert]);
        memset(cnt, 0, ((size_t) L.n_expert + 1)*sizeof(int32_t));
    }
    if (discarded > 0) {
        TIER_LOG("expert_tier: discarded %llu internal pre-request expert selections\n",
                (unsigned long long) discarded);
    }
}

void update() {
    if (g_static_no_sync_active) {
        return;
    }
    if (g_layers.empty()) {
        return;
    }
    if (g_request_scoped && !g_request_seen) {
        // llama_context performs internal warm-up computes while the server is
        // loading. They are not workload observations and must not affect the
        // learned scores or the persistent cumulative profile.
        discard_pre_request_counts();
        return;
    }
    if (g_prefetch_ready) {
        // Keep the completed graph's LUT until its counts have been classified.
        poll_async_completions();
    }

    const size_t begin = g_prefetch_ready ? g_async_layer_cursor % g_layers.size() : 0;
    const bool publish_fixed = g_adapt && g_adapt_interval == adapt_interval::graph;
    for (size_t offset = 0; offset < g_layers.size(); ++offset) {
        auto & L = g_layers[(begin + offset) % g_layers.size()];
        if (L.warm_enabled) {
            const bool updated = maybe_update_warm(L, publish_fixed);
            if (updated || L.warm_maps_dirty) {
                if (L.warm_maps_dirty) {
                    upload_warm_maps(L);
                }
                warm_invariant_abort(L, "update");
            }
        } else {
            harvest_fixed_counts(L);
            if (publish_fixed) {
                maybe_repin_fixed(L);
            }
        }
    }
    if (g_prefetch_ready) {
        // A global in-flight cap would otherwise always favor the first model
        // layers. Rotate admission priority without skipping count harvesting.
        g_async_layer_cursor = (begin + 1) % g_layers.size();
    }
}

bool requires_post_graph_sync() {
    return !g_layers.empty() && !g_static_no_sync_active;
}

void request_begin() {
    std::unique_lock<std::mutex> graph_lock(g_graph_mutex, std::defer_lock);
    if (requires_post_graph_sync()) {
        graph_lock.lock();
    }

    if (g_adapt && g_adapt_interval == adapt_interval::request && g_request_id > 0) {
        uint64_t published = 0;
        for (auto & L : g_layers) {
            if (L.ws.empty()) {
                continue;
            }
            if (L.warm_enabled) {
                llama_expert_cache::state next = L.warm_cache;
                if (maybe_repin_warm_fixed(L, next)) {
                    L.warm_cache = std::move(next);
                    L.lut_host = L.warm_cache.lut();
                    upload_warm_maps(L);
                    warm_invariant_abort(L, "request_repin");
                    published++;
                }
            } else if (maybe_repin_fixed(L)) {
                published++;
            }
        }
        if (published > 0) {
            TIER_LOG("expert_tier: request boundary published %llu fixed repins before request %llu\n",
                    (unsigned long long) published, (unsigned long long) (g_request_id + 1));
        }
    }

    g_request_id++;
    g_request_seen = true;
    if (g_replan_max > 0 || g_replan_trace) {
        g_replan_first = true;
        g_replan_tokens = 0;
        g_replan_seen = 0;
        clear_prompt_counts();
    }
    llama_expert_lookahead::request_begin();
    if (!g_warm_reset_request) {
        return;
    }
    for (auto & L : g_layers) {
        if (L.warm_enabled) {
            L.warm_cache.reset_warm_ages();
            if (g_warm_admission != warm_admission_mode::immediate) {
                L.warm_admission.reset(L.n_expert, (uint64_t) g_warm_admission_window);
            }
            if (g_warm_admission == warm_admission_mode::frequency) {
                std::fill(L.warm_frequency.begin(), L.warm_frequency.end(), 0.0f);
            }
            warm_invariant_abort(L, "request_begin");
        }
    }
}

void request_end() {
    llama_expert_lookahead::request_end();
    if (g_replan_trace) {
        trace_decode_coverage();
        clear_prompt_counts();
    }
    if (!g_usage_checkpoint_request || g_usage_path.empty()) {
        return;
    }

    std::unique_lock<std::mutex> graph_lock(g_graph_mutex, std::defer_lock);
    if (requires_post_graph_sync()) {
        graph_lock.lock();
    }
    if (write_usage_profile_atomic()) {
        TIER_LOG("expert_tier: atomically checkpointed learned usage after request %llu to %s\n",
                (unsigned long long) g_request_id, g_usage_path.c_str());
    }
}

std::vector<uint8_t> fixed_expert_mask(int il, int n_expert) {
    if (n_expert <= 0) {
        return {};
    }
    std::vector<uint8_t> result((size_t) n_expert, 0);
    if (il < 0 || il >= (int) g_layers.size()) {
        return result;
    }
    const auto & layer = g_layers[(size_t) il];
    const int limit = std::min(n_expert, layer.n_expert);
    for (int expert = 0; expert < limit; ++expert) {
        const int slot = expert < (int) layer.lut_host.size() ? layer.lut_host[(size_t) expert] : layer.sentinel;
        result[(size_t) expert] = slot >= 0 && slot < layer.n_fixed ? 1 : 0;
    }
    return result;
}

size_t expert_weight_bytes(const llama_model & model) {
    size_t b = 0;
    for (int il = 0; il < (int) model.hparams.n_layer(); il++) {
        const llama_layer & l = model.layers[il];
        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            if (w) {
                b += ggml_nbytes(w);
            }
        }
    }
    return b;
}

static bool explicitly_requested_by_env() {
    static const char * controls[] = {
        "LLAMA_EXPERT_HOT",
        "LLAMA_EXPERT_HOT_SET",
        "LLAMA_EXPERT_S",
        "LLAMA_EXPERT_PLACEMENT",
        "LLAMA_EXPERT_ADAPT",
        "LLAMA_EXPERT_ADAPT_INTERVAL",
        "LLAMA_EXPERT_ADAPT_CUDA_GRAPHS",
        "LLAMA_EXPERT_STATS",
        "LLAMA_EXPERT_USAGE",
        "LLAMA_EXPERT_USAGE_CHECKPOINT",
        "LLAMA_EXPERT_STATS_JSON",
        "LLAMA_EXPERT_TIMING",
        "LLAMA_EXPERT_CPU_CHUNK",
        "LLAMA_EXPERT_CPU_ACT_PARALLEL",
        "LLAMA_EXPERT_CPU_PIPELINE",
        "LLAMA_EXPERT_CPU_ASYNC",
        "LLAMA_EXPERT_CPU_DOWN_PREFETCH",
        "LLAMA_EXPERT_CPU_REUSE_ROWS",
        "LLAMA_EXPERT_CPU_MULTI_ROW",
        "LLAMA_EXPERT_SHARED_HOT_IDS",
        "LLAMA_EXPERT_WARM_SLOTS",
        "LLAMA_EXPERT_BW_PROFILE",
        "LLAMA_EXPERT_STATIC_NO_SYNC",
        "LLAMA_EXPERT_LOOKAHEAD_TRACE",
    };
    for (const char * name : controls) {
        if (getenv(name) != nullptr) {
            return true;
        }
    }
    return false;
}

void configure_enabled(bool enabled) {
    g_configured_enabled = enabled;

    // CUDA graph support caches its environment decision during model load,
    // before init() sees the model tensors. Establish the safe mutable-weight
    // policy here; common.cpp calls this before llama_model_load_from_file().
    const char * adapt_env = getenv("LLAMA_EXPERT_ADAPT");
    const bool tier_requested = enabled || explicitly_requested_by_env();
    const bool adapt_requested = adapt_env ? atoi(adapt_env) != 0 : tier_requested;
    const char * warm_slots = getenv("LLAMA_EXPERT_WARM_SLOTS");
    const bool warm_requested = warm_slots && strcmp(warm_slots, "0");
    const bool mutable_weights = adapt_requested || warm_requested;
    const bool keep_cuda_graphs = getenv("LLAMA_EXPERT_ADAPT_CUDA_GRAPHS") &&
            !strcmp(getenv("LLAMA_EXPERT_ADAPT_CUDA_GRAPHS"), "1");
    if (mutable_weights && (!keep_cuda_graphs || getenv("GGML_CUDA_DISABLE_GRAPHS"))) {
        if (!getenv("GGML_CUDA_DISABLE_GRAPHS")) {
#if defined(_WIN32)
            _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
            setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
        }
        g_mutable_disabled_cuda_graphs = true;
    }
}

void configure_request_scoped(bool enabled) {
    g_request_scoped = enabled;
    g_request_seen = false;
    llama_expert_lookahead::configure_request_scoped(enabled);
}

static void lock_cold_experts(double gib);

// one region per fully pinned layer: the address range of its hot weights and LUTs, lent only when nothing
// else lives inside it
static void build_lend_regions() {
    struct item { char * a; char * b; int il; };
    std::vector<item> items;
    for (ggml_tensor * t = ggml_get_first_tensor(g_ctx_gpu); t; t = ggml_get_next_tensor(g_ctx_gpu, t)) {
        int il = -1;
        for (auto & [w, s] : g_stores) {
            if (s.w_hot == t || s.lut == t) {
                il = s.full ? s.il : -2;
                break;
            }
        }
        items.push_back({(char *) t->data, (char *) t->data + ggml_nbytes(t), il});
    }
    std::sort(items.begin(), items.end(), [](const item & x, const item & y) { return x.a < y.a; });
    std::map<int, lend_region> by_layer;
    for (auto & [w, s] : g_stores) {
        if (!s.full) {
            continue;
        }
        lend_region & r = by_layer[s.il];
        r.il  = s.il;
        r.buf = s.w_hot->buffer;
        r.stores.push_back({&s, w});
        for (ggml_tensor * t : {s.w_hot, s.lut}) {
            char * a   = (char *) t->data;
            char * b   = a + ggml_nbytes(t);
            char * end = r.base ? std::max(b, r.base + r.size) : b;
            r.base = r.base ? std::min(r.base, a) : a;
            r.size = (size_t) (end - r.base);
        }
    }
    for (auto & [il, r] : by_layer) {
        bool alone = true;
        for (const item & it : items) {
            if (it.b > r.base && it.a < r.base + r.size && it.il != il) {
                alone = false;
            }
        }
        if (alone) {
            r.run = g_lend_run_next++;
            g_lend.push_back(r);
        }
    }
    if (!g_lend.empty()) {
        size_t min_size = SIZE_MAX;
        for (const auto & r : g_lend) {
            min_size = std::min(min_size, r.size);
        }
        TIER_LOG("%s: %zu fully pinned layers lend their memory to the prefill expert prefetch (%.2f MiB each or more)\n",
                __func__, g_lend.size(), min_size/(1024.0*1024.0));
    }
}

// LLAMA_EXPERT_LEND_RESTORE_STAGED=1 (default 0): a returned region is written back through two pinned staging
// buffers on a stream of its own, the CPU copy of one chunk overlapping the transfer of the other, instead of one
// blocking copy per expert slice from the mapped model (which runs at 3.7-5.5 GB/s)
static bool lend_restore_staged_requested() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_EXPERT_LEND_RESTORE_STAGED");
        return e && atoi(e) != 0;
    }();
    return v;
}

struct restore_stager {
    bool                  tried   = false;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buf[2]  = {};
    ggml_backend_event_t  ev[2]   = {};
    char *                ptr[2]  = {};
    bool                  pending[2] = {};
    size_t                cap     = 0;
};
static restore_stager g_rs;

static bool restore_stager_ready(ggml_backend_buffer_t dst) {
    if (g_rs.tried) {
        return g_rs.backend != nullptr;
    }
    g_rs.tried = true;
    ggml_backend_dev_t dev = dst ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst)) : nullptr;
    ggml_backend_dev_props props = {};
    if (dev) {
        ggml_backend_dev_get_props(dev, &props);
    }
    ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (!dev || !props.caps.async || !props.caps.events || !host_buft) {
        TIER_LOG("expert_tier: LLAMA_EXPERT_LEND_RESTORE_STAGED needs async copies, events and pinned host memory\n");
        return false;
    }
    g_rs.cap = 32u << 20;
    bool ok = (g_rs.backend = ggml_backend_dev_init(dev, nullptr)) != nullptr;
    for (int b = 0; ok && b < 2; ++b) {
        g_rs.buf[b] = ggml_backend_buft_alloc_buffer(host_buft, g_rs.cap);
        g_rs.ev[b]  = ggml_backend_event_new(dev);
        ok = g_rs.buf[b] && g_rs.ev[b];
        g_rs.ptr[b] = ok ? (char *) ggml_backend_buffer_get_base(g_rs.buf[b]) : nullptr;
    }
    if (!ok) {
        TIER_LOG("expert_tier: cannot allocate the lend restore staging buffers, restoring with blocking copies\n");
        for (int b = 0; b < 2; ++b) {
            if (g_rs.ev[b]) {
                ggml_backend_event_free(g_rs.ev[b]);
            }
            if (g_rs.buf[b]) {
                ggml_backend_buffer_free(g_rs.buf[b]);
            }
            g_rs.ev[b] = nullptr;
            g_rs.buf[b] = nullptr;
        }
        if (g_rs.backend) {
            ggml_backend_free(g_rs.backend);
        }
        g_rs.backend = nullptr;
        return false;
    }
    TIER_LOG("expert_tier: slot writes (lent region restores, prompt replans) go through 2 x %zu MiB pinned staging buffers\n", g_rs.cap >> 20);
    return true;
}

// collects the writes of one restore; staged: packed into the pinned buffers, else one blocking copy each
struct restore_writer {
    struct piece { ggml_tensor * t; size_t off; size_t size; size_t at; };
    bool staged = false;
    int  b      = 0;
    size_t used = 0;
    std::vector<piece> pieces;
    std::vector<llama_expert_pages::copy_job> copies; // page cache management: read by several threads in flush()

    void flush() {
        if (used == 0) {
            return;
        }
        llama_expert_pages::copy(copies);
        copies.clear();
        for (const piece & p : pieces) {
            ggml_backend_tensor_set_async(g_rs.backend, p.t, g_rs.ptr[b] + p.at, p.off, p.size);
        }
        ggml_backend_event_record(g_rs.ev[b], g_rs.backend);
        g_rs.pending[b] = true;
        pieces.clear();
        used = 0;
        b ^= 1;
        if (g_rs.pending[b]) {
            ggml_backend_event_synchronize(g_rs.ev[b]);
            g_rs.pending[b] = false;
        }
    }
    void write(ggml_tensor * t, const void * src, size_t off, size_t size) {
        if (!staged) {
            ggml_backend_tensor_set(t, src, off, size);
            return;
        }
        while (size > 0) {
            if (used == g_rs.cap) {
                flush();
            }
            const size_t n = std::min(size, g_rs.cap - used);
            if (llama_expert_pages::active()) {
                copies.push_back({g_rs.ptr[b] + used, src, n});
            } else {
                memcpy(g_rs.ptr[b] + used, src, n);
            }
            pieces.push_back({t, off, n, used});
            used += n;
            off  += n;
            src   = (const char *) src + n;
            size -= n;
        }
    }
    void finish() {
        if (staged) {
            flush();
            ggml_backend_synchronize(g_rs.backend);
            g_rs.pending[0] = g_rs.pending[1] = false;
        }
    }
};

// LLAMA_EXPERT_DECODE_REPLAN_ASYNC=n (default 0): a decode replan only demotes the residents that leave. A thread copies
// the newcomers into their slots while the next graphs run, and the n-th graph after the replan uses them. The graph
// count is fixed, so the output does not depend on the speed of the copy. Every other store write waits for it first.
struct upload_slot  { int il; int slot; int expert; };
struct upload_piece { ggml_tensor * t; const char * src; size_t off; size_t size; };
struct slot_uploads {
    std::vector<upload_slot>  slots;
    std::vector<upload_piece> pieces;
    std::future<void>         task;
    ggml_backend_sched_t      sched  = nullptr; // runs the graphs that read the stores
    int                       graphs = 0;
};
static slot_uploads g_up;

static void start_uploads(ggml_backend_sched_t sched) {
    if (g_up.slots.empty()) {
        return;
    }
    g_up.sched  = sched;
    g_up.graphs = 0;
    g_up.task   = std::async(std::launch::async, [] {
        restore_writer out;
        out.staged = true;
        for (const upload_piece & p : g_up.pieces) {
            out.write(p.t, p.src, p.off, p.size);
        }
        out.finish();
    });
}

// the uploaded experts become hot; sync: graphs that read the maps may still run
static void finish_uploads(bool sync) {
    if (g_up.slots.empty()) {
        return;
    }
    g_up.task.get();
    if (sync && g_up.sched) {
        ggml_backend_sched_synchronize(g_up.sched);
    }
    std::vector<uint8_t> changed(g_layers.size(), 0);
    for (const upload_slot & u : g_up.slots) {
        layer_tier & L = g_layers[(size_t) u.il];
        L.lut_host[u.expert]  = u.slot;
        L.slot_expert[u.slot] = u.expert;
        changed[(size_t) u.il] = 1;
    }
    restore_writer out;
    out.staged = true;
    for (auto & L : g_layers) {
        for (auto & kv : L.ws) {
            if (changed[(size_t) (&L - g_layers.data())]) {
                out.write(kv.second->lut, L.lut_host.data(), 0, L.n_expert*sizeof(int32_t));
            }
        }
    }
    out.finish();
    std::vector<int32_t> mask;
    for (auto & L : g_layers) {
        if (!changed[(size_t) (&L - g_layers.data())]) {
            continue;
        }
        mask.resize(L.n_expert);
        for (int e = 0; e < L.n_expert; ++e) {
            mask[e] = L.lut_host[e] == L.sentinel ? 1 : 0;
        }
        for (auto & kv : L.ws) {
            ggml_backend_tensor_set(kv.second->mask, mask.data(), 0, L.n_expert*sizeof(int32_t));
        }
        fixed_invariant_abort(L, "finish_uploads");
    }
    g_up.slots.clear();
    g_up.pieces.clear();
}

void release_sched(ggml_backend_sched_t sched) {
    if (g_up.sched == sched) {
        finish_uploads(false);
        g_up.sched = nullptr;
    }
}

// queues the host weights (and the identity LUT of a full store) of a returned region
static void restore_lend_region_writes(lend_region & r, restore_writer & out) {
    static std::vector<char> zeros;
    for (auto & [s, w] : r.stores) {
        const int64_t n_expert = w->ne[2];
        const size_t  slice    = ggml_nbytes(w)/n_expert;
        const int     n_layer  = (int) g_layers.size();
        const layer_tier * L = s->il >= 0 && s->il < n_layer ? &g_layers[(size_t) s->il] : nullptr;
        // the published LUT says which expert each slot must hold (fixed and warm slots alike)
        const int32_t sentinel = (int32_t) (ggml_nbytes(s->w_hot)/slice - 1);
        bool identity = L && (int64_t) L->lut_host.size() == n_expert;
        for (int64_t e = 0; identity && e < n_expert; ++e) {
            identity = L->lut_host[e] == e;
        }
        if (identity) {
            out.write(s->w_hot, w->data, 0, ggml_nbytes(w));
        } else if (L) {
            for (int64_t e = 0; e < n_expert && e < (int64_t) L->lut_host.size(); ++e) {
                const int32_t sl = L->lut_host[e];
                if (sl >= 0 && sl < sentinel && slice*sl < s->lend_bytes) {
                    out.write(s->w_hot, (const char *) w->data + slice*e, slice*sl, slice);
                }
            }
        }
        // the sentinel slot stays zero; full stores never route to it, but keep the invariant
        if (slice*(size_t) sentinel < s->lend_bytes) {
            if (zeros.size() < slice) {
                zeros.assign(slice, 0);
            }
            out.write(s->w_hot, zeros.data(), slice*(size_t) sentinel, slice);
        }
        if (L) {
            out.write(s->lut, L->lut_host.data(), 0, n_expert*sizeof(int32_t));
        }
    }
    r.dirty = false;
}

// copies the host weights back over returned regions, with one flush for all of them
static void restore_lend_regions(const std::vector<lend_region *> & rs) {
    if (rs.empty()) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    lend_region & r0 = *rs[0];
    restore_writer out;
    out.staged = lend_restore_staged_requested() &&
            restore_stager_ready(r0.buf ? r0.buf : (r0.stores.empty() ? nullptr : r0.stores[0].first->w_hot->buffer));
    for (lend_region * r : rs) {
        restore_lend_region_writes(*r, out);
    }
    out.finish();
    g_lend_restores++;
    g_lend_restore_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void clear_prompt_counts() {
    for (auto & L : g_layers) {
        if (L.sd && L.sd->counts && L.sd->counts->data) {
            memset(L.sd->counts->data, 0, ((size_t) L.n_expert + 1)*sizeof(int32_t));
        }
        std::fill(L.prompt_counts.begin(), L.prompt_counts.end(), 0u);
        std::fill(L.trace_seen.begin(), L.trace_seen.end(), 0u);
        std::fill(L.replan_seen.begin(), L.replan_seen.end(), 0u);
        std::fill(L.replan_use.begin(), L.replan_use.end(), 0.0f);
    }
}

// replan trace: the selections counted since the last call, and how many of them the hot set of that time served
static uint64_t g_trace_served = 0;
static uint64_t g_trace_total  = 0;
static void trace_account() {
    if (!g_replan_trace) {
        return;
    }
    for (auto & L : g_layers) {
        if (L.warm_enabled || L.ws.empty() || !L.sd || !L.sd->counts || !L.sd->counts->data || L.sd->full) {
            continue;
        }
        const int32_t * c = (const int32_t *) L.sd->counts->data;
        L.trace_seen.resize(L.n_expert, 0);
        for (int e = 0; e < L.n_expert; ++e) {
            const uint32_t n = (uint32_t) std::max<int32_t>(0, c[e]);
            const uint32_t d = n > L.trace_seen[e] ? n - L.trace_seen[e] : 0;
            g_trace_total  += d;
            g_trace_served += L.lut_host[e] != L.sentinel ? d : 0;
            L.trace_seen[e] = n;
        }
    }
}

// One layer of the prompt replan: the residents the prompt routed to least (ties: lowest seed/learned score) give
// their slots to the prompt's most-routed cold experts, in count order, while the newcomer was routed more often than
// the resident and at least twice. Queues the weight and LUT writes; the caller publishes the CPU masks after them.
static void ensure_seed_resident(layer_tier & L) {
    if ((int) L.seed_resident.size() == L.n_expert) {
        return;
    }
    L.seed_resident.assign(L.n_expert, 0);
    for (int e = 0; e < L.n_expert; ++e) {
        L.seed_resident[e] = L.lut_host[e] != L.sentinel ? 1 : 0;
    }
}

#if defined(__linux__)
// host pages of one expert slice; inner = only the pages that lie fully inside it
static std::pair<uintptr_t, uintptr_t> slice_pages(const void * p, size_t size, bool inner) {
    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t b = (uintptr_t) p;
    const uintptr_t e = b + size;
    return inner ? std::make_pair((b + page - 1) & ~(page - 1), e & ~(page - 1))
                 : std::make_pair(b & ~(page - 1), (e + page - 1) & ~(page - 1));
}
#endif

static int prompt_replan_layer(layer_tier & L, const std::vector<float> & cnt, restore_writer & out, size_t & bytes,
        std::vector<std::pair<uintptr_t, uintptr_t>> & promoted) {
    ensure_seed_resident(L);
    // Both terms are shares, so the margin is independent of request length.
    double margin = g_replan_first ? g_replan_first_margin : g_replan_margin;
    if (!g_replan_first && g_replan_seen > 0) {
        margin = std::max(margin, (double) g_replan_payback/(double) g_replan_seen);
    }
    double cnt_sum = 0.0;
    double score_sum = 0.0;
    for (int e = 0; e < L.n_expert; ++e) {
        cnt_sum   += cnt[e];
        score_sum += std::max(0.0f, L.score[e]);
    }
    const double kc = cnt_sum > 0.0 ? 1.0/cnt_sum : 0.0;
    const double ks = score_sum > 0.0 ? g_replan_seed_weight/score_sum : 0.0;
    auto value = [&](int e) { return kc*cnt[e] + ks*std::max(0.0f, L.score[e]); };

    std::vector<int> victims;
    std::vector<int> vacant;
    for (int slot = 0; slot < (L.n_open >= 0 ? L.n_open : L.sentinel); ++slot) {
        (L.slot_expert[slot] < 0 ? vacant : victims).push_back(slot);
    }
    const int n_fill = std::min((int) vacant.size(), g_kv_fill);
    std::sort(victims.begin(), victims.end(), [&](int a, int b) {
        const int ea = L.slot_expert[a];
        const int eb = L.slot_expert[b];
        const double va = value(ea);
        const double vb = value(eb);
        return va != vb ? va < vb : L.score[ea] < L.score[eb];
    });
    std::vector<int> cands;
    for (int e = 0; e < L.n_expert; ++e) {
        if (L.lut_host[e] == L.sentinel && (cnt[e] >= 1.5f || n_fill > 0)) {
            cands.push_back(e);
        }
    }
    auto better = [&](int a, int b) {
        const double va = value(a);
        const double vb = value(b);
        return va != vb ? va > vb : L.score[a] > L.score[b];
    };
    if (g_replan_decode_interval > 0) {
        std::partial_sort(cands.begin(), cands.begin() + std::min(n_fill + g_replan_max, (int) cands.size()), cands.end(), better);
    } else {
        std::sort(cands.begin(), cands.end(), better);
    }

    // empty slots first (no margin, nobody leaves), then swaps
    const int fills = std::min(n_fill, (int) cands.size());
    const int limit = fills + std::min({ g_replan_max, (int) victims.size(), (int) cands.size() - fills });
    std::vector<int32_t> next_lut = L.lut_host;
    const bool later = g_replan_async > 0 && g_replan_decode_interval > 0 && out.staged;
    int n = 0;
    for (; n < limit; ++n) {
        const int slot      = n < fills ? vacant[n] : victims[n - fills];
        const int incumbent = L.slot_expert[slot];
        const int expert    = cands[n];
        if (incumbent >= 0 && (cnt[expert] < 1.5f || value(expert) <= value(incumbent) + margin)) {
            break;
        }
        for (auto & kv : L.ws) {
            const ggml_tensor * w = kv.first;
            store & st = *kv.second;
            const size_t slice = ggml_nbytes(w)/L.n_expert;
            if (slice != w->nb[2] || slice != st.w_hot->nb[2]) {
                TIER_LOG("expert_tier: FATAL non-contiguous expert slice layer=%d tensor=%s slice=%zu source_stride=%zu hot_stride=%zu\n",
                        L.il, w->name, slice, w->nb[2], st.w_hot->nb[2]);
                abort();
            }
            if (later) {
                g_up.pieces.push_back({st.w_hot, (const char *) w->data + slice*expert, slice*slot, slice});
            } else {
                out.write(st.w_hot, (const char *) w->data + slice*expert, slice*slot, slice);
            }
            bytes += slice;
#if defined(__linux__)
            // the demoted expert runs on the CPU from now on: its host pages left the page cache long ago (the RAM
            // lock holds cold experts only), read them now instead of faulting them in during the decode
            if (g_replan_pages >= 1 && incumbent >= 0) {
                const auto r = slice_pages((const char *) w->data + slice*incumbent, slice, false);
                prefetch_slab(w->data, r.first, r.second);
            }
            if (g_replan_pages >= 2 && !later) {
                const auto r = slice_pages((const char *) w->data + slice*expert, slice, true);
                if (r.second > r.first) {
                    promoted.push_back(r);
                }
            }
#endif
        }
        if (incumbent >= 0) {
            next_lut[incumbent] = L.sentinel;
        } else {
            g_kv_filled++;
        }
        if (later) {
            L.slot_expert[slot] = -1;
            g_up.slots.push_back({L.il, slot, expert});
        } else {
            next_lut[expert]    = slot;
            L.slot_expert[slot] = expert;
        }
    }
    if (n == 0) {
        return 0;
    }
    for (auto & kv : L.ws) {
        out.write(kv.second->lut, next_lut.data(), 0, L.n_expert*sizeof(int32_t));
    }
    L.lut_host = std::move(next_lut);
    return n;
}

// LLAMA_EXPERT_PROMPT_REPLAN_TRACE: share of the decode selections (counted from the replan point to the request end)
// that the hot sets of their time served, and that the final hot set, the seed set and the best static set of the same
// size would have served
static void trace_decode_coverage() {
    trace_account();
    uint64_t total = 0, hot = 0, seed = 0, best = 0;
    std::vector<uint32_t> sorted;
    for (auto & L : g_layers) {
        if (L.warm_enabled || L.ws.empty() || !L.sd || !L.sd->counts || !L.sd->counts->data || L.sd->full) {
            continue;
        }
        ensure_seed_resident(L);
        const int32_t * c = (const int32_t *) L.sd->counts->data;
        sorted.assign(L.n_expert, 0);
        for (int e = 0; e < L.n_expert; ++e) {
            const uint32_t n = (uint32_t) std::max<int32_t>(0, c[e]);
            total += n;
            hot   += L.lut_host[e] != L.sentinel ? n : 0;
            seed  += L.seed_resident[e] ? n : 0;
            sorted[e] = n;
        }
        const int k = std::min(L.n_open >= 0 ? L.n_open : L.sentinel, L.n_expert);
        std::partial_sort(sorted.begin(), sorted.begin() + k, sorted.end(), std::greater<uint32_t>());
        for (int i = 0; i < k; ++i) {
            best += sorted[i];
        }
    }
    if (total > 0) {
        TIER_LOG("expert_tier: decode coverage over %llu selections: served %.1f%%, final hot set %.1f%%, seed set %.1f%%, best static set %.1f%%\n",
                (unsigned long long) total, g_trace_total > 0 ? 100.0*g_trace_served/g_trace_total : 0.0, 100.0*hot/total, 100.0*seed/total, 100.0*best/total);
    }
    g_trace_served = 0;
    g_trace_total  = 0;
}

// slots of a layer whose memory the tier holds in every store
static int kv_open_slots(const layer_tier & L) {
    size_t n = SIZE_MAX;
    for (const auto & [w, s] : L.ws) {
        n = std::min(n, s->own_bytes/(ggml_nbytes(w)/L.n_expert));
    }
    return (int) std::min(n, (size_t) L.sentinel);
}

// the context grew: chunks below the limit go back to the KV cache, zeroed like the cells it never used
static void kv_take_back() {
    size_t held = g_kv_held;
    while (held > 0 && g_kv_chunks[held - 1].first_cell < g_kv.limit) {
        held--;
    }
    if (held == g_kv_held) {
        return;
    }
    // graphs of any context may still read the slots
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(g_kv.buf);
    g_chunked->synchronize(buft);
    finish_uploads(false);
    const size_t chunk_size = g_chunked->chunk_size(buft);
    std::vector<uint8_t> touched(g_layers.size(), 0);
    for (size_t i = held; i < g_kv_held; ++i) {
        g_kv_chunks[i].s->own_bytes -= chunk_size;
        touched[(size_t) g_kv_chunks[i].il] = 1;
    }
    std::vector<int32_t> mask;
    for (auto & L : g_layers) {
        if (L.ws.empty() || !touched[(size_t) L.il]) {
            continue;
        }
        const int n_open = kv_open_slots(L);
        bool changed = false;
        for (int slot = n_open; slot < L.n_open; ++slot) {
            const int expert = L.slot_expert[slot];
            if (expert >= 0) {
                L.lut_host[expert]  = L.sentinel;
                L.slot_expert[slot] = -1;
                changed = true;
            }
        }
        L.n_open = n_open;
        if (!changed) {
            continue;
        }
        mask.resize(L.n_expert);
        for (int e = 0; e < L.n_expert; ++e) {
            mask[e] = L.lut_host[e] == L.sentinel ? 1 : 0;
        }
        for (auto & [w, s] : L.ws) {
            ggml_backend_tensor_set(s->lut,  L.lut_host.data(), 0, L.n_expert*sizeof(int32_t));
            ggml_backend_tensor_set(s->mask, mask.data(),       0, L.n_expert*sizeof(int32_t));
        }
        fixed_invariant_abort(L, "kv_take_back");
    }
    for (size_t i = held; i < g_kv_held; ++i) {
        g_chunked->zero(g_kv.buf, g_kv_chunks[i].chunk, 1);
        g_kv.lent[g_kv_chunks[i].chunk] = 0;
    }
    g_kv_taken += g_kv_held - held;
    g_kv_held = held;
}

// a replan point: chunks the context no longer uses open slots again. The caller synchronized the target's scheduler.
static void kv_reopen() {
    if (!g_kv.owner || g_kv_chunks.empty()) {
        return;
    }
    // the margin only delays the lending: raising the limit here would leave the chunks below it with the tier while
    // kv_use takes them for returned
    const uint32_t limit = std::max(g_kv_min_cells, std::min(g_kv.used + g_kv_margin, g_kv.n_cells));
    if (limit >= g_kv.limit) {
        return;
    }
    g_kv.limit = limit;
    const size_t before     = g_kv_held;
    const size_t chunk_size = g_chunked->chunk_size(ggml_backend_buffer_get_type(g_kv.buf));
    while (g_kv_held < g_kv_chunks.size() && g_kv_chunks[g_kv_held].first_cell >= g_kv.limit) {
        const kv_chunk & c = g_kv_chunks[g_kv_held++];
        c.s->own_bytes += chunk_size;
        g_kv.lent[c.chunk] = 1;
    }
    if (g_kv_held == before) {
        return;
    }
    g_kv_given += g_kv_held - before;
    for (auto & L : g_layers) {
        if (!L.ws.empty() && L.n_open >= 0) {
            L.n_open = kv_open_slots(L);
        }
    }
}

uint64_t graph_generation() {
    return g_graph_generation;
}

static bool kv_layers_requested() {
    const char * e = getenv("LLAMA_EXPERT_LEND_KV_LAYERS");
    return e && e[0];
}

static void read_kv_lend_env() {
    const auto env_u32 = [](const char * name, uint32_t def) {
        int v = 0;
        return parse_nonnegative_int(getenv(name), v) ? (uint32_t) v : def;
    };
    g_kv_min_cells = env_u32("LLAMA_EXPERT_LEND_KV_MIN_CELLS", 4096);
    g_kv_margin    = env_u32("LLAMA_EXPERT_LEND_KV_MARGIN", 1024);
    g_kv_fill      = (int) env_u32("LLAMA_EXPERT_LEND_KV_FILL", 4);
}

// the context grows to n_cells: the layers that lie there leave the device
static void kv_layers_take_back(uint32_t n_cells) {
    bool synced = false;
    for (kv_layer & l : g_kv_layers) {
        if (!l.resident || l.first_cell >= n_cells) {
            continue;
        }
        if (!synced) {
            // graphs of any context may still read the weights
            g_chunked->synchronize(ggml_backend_buffer_get_type(g_kv.buf));
            synced = true;
        }
        for (size_t c : l.chunks) {
            g_chunked->zero(g_kv.buf, c, 1);
            g_kv.lent[c] = 0;
        }
        for (auto & [s, w] : l.stores) {
            s->away = true;
        }
        l.resident = false;
        g_kv_taken += l.chunks.size();
        g_graph_generation++;
        TIER_LOG("expert_tier: layer %d leaves the KV memory, the context needs %u cells\n", l.il, n_cells);
    }
}

// uploads the layers whose cells are free (again)
static void kv_layers_fill() {
    if (!g_kv.owner) {
        return;
    }
    const uint32_t limit = std::max(g_kv_min_cells, std::min(g_kv.used + g_kv_margin, g_kv.n_cells));
    for (kv_layer & l : g_kv_layers) {
        if (l.resident || l.first_cell < limit) {
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        // the last graph may still write these cells
        g_chunked->synchronize(ggml_backend_buffer_get_type(g_kv.buf));
        restore_writer out;
        out.staged = lend_restore_staged_requested() && restore_stager_ready(l.stores[0].first->w_hot->buffer);
        size_t bytes = 0;
        for (auto & [s, w] : l.stores) {
            out.write(s->w_hot, w->data, 0, ggml_nbytes(w));
            bytes += ggml_nbytes(w);
        }
        out.finish();
        size_t n_bad = 0;
        for (auto & [s, w] : l.stores) {
            s->away = false;
            if (lend_verify_requested()) {
                std::vector<char> got(ggml_nbytes(w));
                ggml_backend_tensor_get(s->w_hot, got.data(), 0, got.size());
                n_bad += memcmp(got.data(), w->data, got.size()) != 0;
            }
        }
        for (size_t c : l.chunks) {
            g_kv.lent[c] = 1;
        }
        l.resident = true;
        g_kv_given += l.chunks.size();
        g_graph_generation++;
        TIER_LOG("expert_tier: layer %d enters the free KV memory above cell %u, %.1f MiB in %.1f ms%s\n", l.il, l.first_cell,
                bytes/1048576.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                n_bad > 0 ? ", MISMATCH" : "");
    }
}

ggml_backend_buffer_t kv_alloc(const void * owner, ggml_context * ctx, ggml_backend_buffer_type_t buft, uint32_t n_cells) {
    const char * env = getenv("LLAMA_EXPERT_LEND_KV");
    if (!env || atoi(env) == 0 || g_kv.owner || (!g_configured_enabled && !explicitly_requested_by_env())) {
        return nullptr;
    }
    // slots are fitted after the KV cache exists, whole layers join a hot set that was pinned before it
    if (kv_layers_requested() ? !g_hot_set_mode || !g_kv_layers.empty() : !g_layers.empty()) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    g_chunked = reg ? (const ggml_backend_chunked_i *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunked") : nullptr;
    const size_t chunk_size = g_chunked ? g_chunked->chunk_size(buft) : 0;
    if (chunk_size == 0) {
        TIER_LOG("expert_tier: LLAMA_EXPERT_LEND_KV needs a backend with chunked buffers (CUDA)\n");
        return nullptr;
    }
    // tensors of whole chunks start at a chunk, so that a chunk holds cells of one tensor
    std::vector<std::pair<ggml_tensor *, size_t>> at;
    size_t size = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src) {
            continue;
        }
        const size_t n = ggml_backend_buft_get_alloc_size(buft, t);
        size = GGML_PAD(size, n >= chunk_size ? chunk_size : ggml_backend_buft_get_alignment(buft));
        at.push_back({t, size});
        size += n;
    }
    const size_t n_chunks = (size + chunk_size - 1)/chunk_size;
    ggml_backend_buffer_t buf = n_chunks > 0 ? g_chunked->alloc(buft, n_chunks) : nullptr;
    if (!buf) {
        return nullptr;
    }
    g_kv         = {};
    g_kv.owner   = owner;
    g_kv.buf     = buf;
    g_kv.n_cells = n_cells;
    g_kv.lent.assign(n_chunks, 0);
    g_kv.first_cell.assign(n_chunks, UINT32_MAX);
    char * base = (char *) ggml_backend_buffer_get_base(buf);
    for (const auto & [t, off] : at) {
        ggml_backend_tensor_alloc(buf, t, base + off);
        const bool by_cell = t->ne[1] == (int64_t) n_cells && t->ne[2] == 1 && t->ne[3] == 1;
        for (size_t c = off/chunk_size; c*chunk_size < off + ggml_nbytes(t); ++c) {
            const size_t start = std::max(c*chunk_size, off) - off;
            g_kv.first_cell[c] = std::min(g_kv.first_cell[c], by_cell ? (uint32_t) (start/t->nb[1]) : 0u);
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src && !t->buffer) {
            ggml_backend_view_init(t);
        }
    }
    return buf;
}

void kv_use(const void * owner, uint32_t n_cells) {
    if (!g_kv.owner || g_kv.owner != owner) {
        return;
    }
    g_kv.used = n_cells;
    if (n_cells > g_kv.limit) {
        g_kv.limit = n_cells;
        kv_take_back();
    }
    kv_layers_take_back(n_cells);
    GGML_ASSERT((g_kv_held == 0 || g_kv_chunks[g_kv_held - 1].first_cell >= n_cells) && "the expert tier holds KV cells in use");
}

bool kv_clear(const void * owner, ggml_backend_buffer_t buf) {
    if (!g_kv.owner || g_kv.owner != owner || g_kv.buf != buf ||
            std::find(g_kv.lent.begin(), g_kv.lent.end(), 1) == g_kv.lent.end()) {
        return false;
    }
    for (size_t c = 0; c < g_kv.lent.size();) {
        size_t n = 0;
        while (c + n < g_kv.lent.size() && !g_kv.lent[c + n]) {
            n++;
        }
        if (n > 0) {
            g_chunked->zero(buf, c, n);
        }
        c += n + 1;
    }
    return true;
}

void kv_free(const void * owner) {
    if (g_kv.owner && g_kv.owner == owner) {
        // the hot stores still map the chunks they hold
        g_kv.owner = nullptr;
        g_kv.buf   = nullptr;
    }
}

void prompt_replan(ggml_backend_sched_t sched, uint32_t n_tokens, bool may_trigger) {
    if ((g_replan_max <= 0 && !g_replan_trace) || g_layers.empty()) {
        return;
    }
    const bool decode = g_replan_decode_interval > 0;
    if (may_trigger && !g_up.slots.empty() && ++g_up.graphs >= g_replan_async) {
        finish_uploads(true);
    }
    const uint64_t window = decode && !g_replan_first ? g_replan_decode_interval : g_replan_min_tokens;
    if (decode) {
        if (!may_trigger || n_tokens > (uint32_t) g_tmax) {
            return;
        }
        g_replan_seen += n_tokens;
        if (g_replan_tokens == 0 || g_replan_tokens < window) {
            g_replan_tokens += n_tokens;
            return;
        }
    } else if (n_tokens >= (uint32_t) g_replan_ubatch) {
        g_replan_tokens += n_tokens;
        return;
    }
    if (g_replan_tokens == 0 || !may_trigger) {
        return;
    }
    const uint64_t counted = g_replan_tokens;
    g_replan_tokens = decode ? n_tokens : 0;
    // Earlier graphs wrote the counts and may still read the hot stores.
    if (sched) {
        ggml_backend_sched_synchronize(sched);
    }
    if (g_replan_max <= 0 || counted < window) {
        clear_prompt_counts(); // the trace counts the decode from here
        return;
    }
    if (decode) {
        trace_account(); // before the hot set changes
    }

    const auto t0 = std::chrono::steady_clock::now();
    reclaim_before_store_write();
    if (lend_verify_requested()) {
        verify_all_stores();
    }
    kv_reopen();
    const uint64_t filled0 = g_kv_filled;
    ggml_backend_buffer_t dst = nullptr;
    for (const auto & L : g_layers) {
        if (!L.ws.empty()) {
            dst = L.ws[0].second->w_hot->buffer;
            break;
        }
    }
    restore_writer out;
    out.staged = restore_stager_ready(dst);

    size_t bytes = 0;
    int swaps = 0;
    std::vector<layer_tier *> changed;
    std::vector<float> cnt;
    std::vector<std::pair<uintptr_t, uintptr_t>> promoted;
    for (auto & L : g_layers) {
        if (L.warm_enabled || L.ws.empty() || !L.sd || !L.sd->counts || !L.sd->counts->data || L.sd->full) {
            continue;
        }
        const int32_t * c = (const int32_t *) L.sd->counts->data;
        cnt.assign(L.n_expert, 0);
        for (int e = 0; e < L.n_expert; ++e) {
            cnt[e] = (float) ((uint32_t) std::max<int32_t>(0, c[e]) + (e < (int) L.prompt_counts.size() ? L.prompt_counts[e] : 0u));
        }
        if (decode && g_replan_keep < 1.0f) {
            L.replan_seen.resize(L.n_expert, 0);
            L.replan_use.resize(L.n_expert, 0.0f);
            for (int e = 0; e < L.n_expert; ++e) {
                const uint32_t n = (uint32_t) cnt[e];
                L.replan_use[e]  = g_replan_keep*(L.replan_use[e] + (float) (n - std::min(n, L.replan_seen[e])));
                L.replan_seen[e] = n;
            }
            cnt = L.replan_use;
        }
        const int n = prompt_replan_layer(L, cnt, out, bytes, promoted);
        if (n > 0) {
            swaps += n;
            changed.push_back(&L);
        }
    }
    out.finish();
#if defined(__linux__) && defined(MADV_PAGEOUT)
    // LLAMA_EXPERT_PROMPT_REPLAN_PAGES=2: the promoted experts' host pages are copied and no longer read by the CPU
    for (const auto & r : promoted) {
        madvise((void *) r.first, r.second - r.first, MADV_PAGEOUT);
    }
#endif

    // the CPU masks last: the next graph sees the new LUT, the new slots and the new masks together
    std::vector<int32_t> mask;
    for (layer_tier * L : changed) {
        mask.assign(L->n_expert, 1);
        for (int e = 0; e < L->n_expert; ++e) {
            mask[e] = L->lut_host[e] == L->sentinel ? 1 : 0;
        }
        for (auto & kv : L->ws) {
            ggml_backend_tensor_set(kv.second->mask, mask.data(), 0, L->n_expert*sizeof(int32_t));
        }
        fixed_invariant_abort(*L, "prompt_replan");
    }
    start_uploads(sched);
    if (!decode) {
        clear_prompt_counts();
    }

    g_replan_runs++;
    g_replan_swaps += (uint64_t) swaps;
    if (!decode || g_replan_first || swaps > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const int fills = (int) (g_kv_filled - filled0);
        TIER_LOG("expert_tier: %s replan after %llu tokens: %d swaps, %d fills in %zu layers, %.1f MiB %s, %.1f ms\n",
                decode ? "decode" : "prompt", (unsigned long long) counted, swaps - fills, fills, changed.size(), bytes/1048576.0, g_up.slots.empty() ? (out.staged ? "staged" : "blocking") : "in the background", ms);
    }
    g_replan_first = false;
}

// layout of the hot stores with LLAMA_EXPERT_LEND_KV
struct kv_plan_store {
    ggml_tensor * w     = nullptr;
    size_t        slice = 0;
    size_t        first = 0;          // its own chunks: [first, first + own) of the arena
    size_t        own   = 0;
    size_t        base  = 0;          // offset of its address range in the window buffer
    std::vector<size_t> kv;           // indices into kv_plan::order
};
struct kv_plan_layer {
    std::vector<kv_plan_store> stores;
    int n_own    = 0; // slots without KV memory
    int n_open   = 0; // slots with all of it
    int sentinel = 0; // the first slot that lies in zero chunks in every store
};
struct kv_plan {
    std::vector<kv_plan_layer> layers;
    std::vector<size_t>        order; // chunks of the KV buffer, highest cells first
    ggml_backend_buffer_t      arena  = nullptr;
    ggml_backend_buffer_t      zero   = nullptr;
    ggml_backend_buffer_t      window = nullptr;
};

// Every step gives the layer with the fewest slots the chunks its next slot needs in each of its weights.
static bool kv_plan_build(kv_plan & plan, ggml_backend_buffer_type_t buft, size_t arena_bytes, int n_expert) {
    const size_t cs = g_chunked->chunk_size(buft);
    for (size_t c = 0; c < g_kv.first_cell.size(); ++c) {
        if (g_kv.first_cell[c] != UINT32_MAX && g_kv.first_cell[c] >= g_kv.limit) {
            plan.order.push_back(c);
        }
    }
    std::stable_sort(plan.order.begin(), plan.order.end(), [](size_t a, size_t b) { return g_kv.first_cell[a] > g_kv.first_cell[b]; });

    const auto distribute = [&](size_t n_chunks, bool own) {
        size_t next = 0;
        std::vector<uint8_t> done(plan.layers.size(), 0);
        for (;;) {
            kv_plan_layer * best = nullptr;
            for (size_t il = 0; il < plan.layers.size(); ++il) {
                kv_plan_layer & l = plan.layers[il];
                if (!done[il] && !l.stores.empty() && l.n_open < n_expert && (!best || l.n_open < best->n_open)) {
                    best = &l;
                }
            }
            if (!best) {
                return next;
            }
            const auto missing = [&](const kv_plan_store & st) {
                const size_t need = ((size_t) (best->n_open + 1)*st.slice + cs - 1)/cs;
                const size_t have = st.own + st.kv.size();
                return need > have ? need - have : 0;
            };
            size_t need = 0;
            for (const auto & st : best->stores) {
                need += missing(st);
            }
            if (next + need > n_chunks) {
                done[(size_t) (best - plan.layers.data())] = 1;
                continue;
            }
            for (auto & st : best->stores) {
                for (size_t n = missing(st); n > 0; --n, ++next) {
                    if (own) {
                        st.own++;
                    } else {
                        st.kv.push_back(next);
                    }
                }
            }
            best->n_open++;
            best->n_own += own ? 1 : 0;
        }
    };
    const size_t n_arena = distribute(arena_bytes/cs, true);
    if (n_arena == 0) {
        return false;
    }
    const size_t n_kv = distribute(plan.order.size(), false);
    plan.order.resize(n_kv);

    plan.arena = g_chunked->alloc(buft, n_arena);
    plan.zero  = plan.arena ? g_chunked->alloc(buft, 1) : nullptr;
    if (!plan.zero) {
        if (plan.arena) {
            ggml_backend_buffer_free(plan.arena);
        }
        return false;
    }
    g_chunked->zero(plan.zero, 0, 1);

    std::vector<ggml_backend_chunk_ref> refs;
    size_t first = 0;
    for (auto & l : plan.layers) {
        for (const auto & st : l.stores) {
            l.sentinel = std::max(l.sentinel, (int) (((st.own + st.kv.size())*cs + st.slice - 1)/st.slice));
        }
        for (auto & st : l.stores) {
            st.base  = refs.size()*cs;
            st.first = first;
            for (size_t i = 0; i < st.own; ++i) {
                refs.push_back({plan.arena, first++});
            }
            for (size_t i : st.kv) {
                refs.push_back({g_kv.buf, plan.order[i]});
            }
            while (refs.size()*cs < st.base + (size_t) (l.sentinel + 1)*st.slice) {
                refs.push_back({plan.zero, 0});
            }
        }
    }
    plan.window = g_chunked->alias(buft, refs.data(), refs.size());
    if (!plan.window) {
        ggml_backend_buffer_free(plan.arena);
        ggml_backend_buffer_free(plan.zero);
        return false;
    }
    int own_min = INT32_MAX, own_max = 0, open_min = INT32_MAX, open_max = 0;
    for (const auto & l : plan.layers) {
        if (!l.stores.empty()) {
            own_min  = std::min(own_min,  l.n_own);
            own_max  = std::max(own_max,  l.n_own);
            open_min = std::min(open_min, l.n_open);
            open_max = std::max(open_max, l.n_open);
        }
    }
    TIER_LOG("expert_tier: LLAMA_EXPERT_LEND_KV: %d..%d hot slots/layer in %.0f MiB, up to %d..%d with %.0f of %.0f MiB of the KV cache while the context is short\n",
            own_min, own_max, n_arena*cs/1048576.0, open_min, open_max, n_kv*cs/1048576.0, ggml_backend_buffer_get_size(g_kv.buf)/1048576.0);
    return true;
}

// Runs of adjacent partial stores, each cut once it holds a prefetch slot (the largest host expert weight). A run
// ends at memory of a full store and never splits a store, so a restore writes only inside its own region.
static void build_partial_lend_regions(size_t slot_size, bool per_store) {
    std::unordered_map<const ggml_tensor *, std::pair<store *, const ggml_tensor *>> owner;
    for (auto & [w, s] : g_stores) {
        owner[s.w_hot] = {&s, w};
        owner[s.lut]   = {&s, w};
    }
    struct item { char * a; char * b; ggml_backend_buffer_t buf; store * s; const ggml_tensor * w; };
    std::vector<item> items;
    for (ggml_tensor * t = ggml_get_first_tensor(g_ctx_gpu); t; t = ggml_get_next_tensor(g_ctx_gpu, t)) {
        auto it = owner.find(t);
        store * s = it == owner.end() ? nullptr : it->second.first;
        items.push_back({(char *) t->data, (char *) t->data + ggml_nbytes(t), t->buffer, s,
                it == owner.end() ? nullptr : it->second.second});
    }
    std::sort(items.begin(), items.end(), [](const item & x, const item & y) { return x.a < y.a; });

    const size_t n_before = g_lend.size();
    lend_region r;
    int run = g_lend_run_next++;
    ggml_backend_buffer_t run_buf = nullptr;
    std::map<const store *, int> n_seen; // tensors of each store inside the run (w_hot and lut)
    for (const item & it : items) {
        if (!it.s || it.s->full || (run_buf && it.buf != run_buf)) {
            r = lend_region();
            n_seen.clear();
            run = g_lend_run_next++;
            run_buf = nullptr;
            if (!it.s || it.s->full) {
                continue;
            }
        }
        run_buf = it.buf;
        if (n_seen[it.s]++ == 0) {
            r.stores.push_back({it.s, it.w});
        }
        r.buf  = it.buf;
        r.base = r.base ? std::min(r.base, it.a) : it.a;
        r.size = (size_t) (std::max(it.b, r.base + r.size) - r.base);
        bool whole = true;
        for (const auto & [s, n] : n_seen) {
            whole = whole && n == 2;
        }
        // one region per store: a lend then spans as many adjacent regions as it needs
        if (whole && (per_store || r.size >= slot_size)) {
            r.run = run;
            g_lend.push_back(r);
            r = lend_region();
            n_seen.clear();
        }
    }
    size_t lent = 0;
    for (size_t i = n_before; i < g_lend.size(); ++i) {
        lent += g_lend[i].size;
    }
    TIER_LOG("%s: %zu regions of partial stores lend %.2f MiB to the prefill expert prefetch (slot %.2f MiB)%s\n",
            __func__, g_lend.size() - n_before, lent/(1024.0*1024.0), slot_size/(1024.0*1024.0),
            per_store ? " and to wide compute buffers" : "");
}

// a run of adjacent free regions that spans at least size bytes: the first one, or from_back the last one
static bool find_free_run(size_t size, bool from_back, size_t & first, size_t & last) {
    const auto is_free = [](const lend_region & r) {
        return r.slot < 0 && r.compute == nullptr && !r.excluded;
    };
    const auto span = [](size_t a, size_t b) {
        return (size_t) (g_lend[b].base + g_lend[b].size - g_lend[a].base);
    };
    const size_t n = g_lend.size();
    if (!from_back) {
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = a; b < n && is_free(g_lend[b]) && g_lend[b].run == g_lend[a].run; ++b) {
                if (span(a, b) >= size) {
                    first = a;
                    last  = b;
                    return true;
                }
            }
        }
        return false;
    }
    for (size_t b = n; b-- > 0;) {
        for (size_t a = b + 1; a-- > 0 && is_free(g_lend[a]) && g_lend[a].run == g_lend[b].run;) {
            if (span(a, b) >= size) {
                first = a;
                last  = b;
                return true;
            }
        }
    }
    return false;
}

static bool lend_get(void * user, int slot, size_t size, ggml_backend_buffer_t * buffer, void ** base) {
    size_t first = 0, last = 0;
    if (!find_free_run(size, false, first, last)) {
        return false;
    }
    for (size_t i = first; i <= last; ++i) {
        g_lend[i].slot  = slot;
        g_lend[i].sched = (ggml_backend_sched_t) user;
    }
    *buffer = g_lend[first].buf;
    *base   = g_lend[first].base;
    return true;
}

// LLAMA_EXPERT_LEND_VERIFY=1 (debug, default 0): reads a returned region back before and after its restore and
// compares the pinned slots, the sentinel slot and the LUT of every store with the host weights
static size_t store_mismatches(const std::vector<std::pair<store *, const ggml_tensor *>> & stores, size_t & n_slots_checked) {
    size_t n_bad = 0;
    n_slots_checked = 0;
    std::vector<char> got;
    std::vector<int32_t> lut;
    for (const auto & [s, w] : stores) {
        const int64_t n_expert = w->ne[2];
        const size_t  slice    = ggml_nbytes(w)/n_expert;
        const size_t  n_slots  = ggml_nbytes(s->w_hot)/slice;
        if (s->il < 0 || s->il >= (int) g_layers.size()) {
            n_bad++;
            continue;
        }
        const layer_tier & L = g_layers[(size_t) s->il];
        got.resize(ggml_nbytes(s->w_hot));
        ggml_backend_tensor_get(s->w_hot, got.data(), 0, got.size());
        std::vector<int32_t> slot_expert(n_slots, -1); // from the published LUT: fixed and warm slots
        for (int64_t e = 0; e < n_expert && e < (int64_t) L.lut_host.size(); ++e) {
            const int32_t sl = L.lut_host[e];
            if (sl >= 0 && (size_t) sl < n_slots - 1) {
                slot_expert[(size_t) sl] = (int32_t) e;
            }
        }
        for (size_t sl = 0; sl < n_slots; ++sl) {
            const int32_t e = slot_expert[sl];
            const char * g = got.data() + slice*sl;
            if (e >= 0) {
                n_bad += memcmp(g, (const char *) w->data + slice*e, slice) != 0;
            } else if (sl == n_slots - 1) {
                n_bad += std::any_of(g, g + slice, [](char c) { return c != 0; });
            } else {
                continue;
            }
            n_slots_checked++;
        }
        lut.resize(n_expert);
        ggml_backend_tensor_get(s->lut, lut.data(), 0, n_expert*sizeof(int32_t));
        n_bad += lut != L.lut_host;
    }
    return n_bad;
}

static size_t lend_region_mismatches(const lend_region & r, size_t & n_slots_checked) {
    return store_mismatches(r.stores, n_slots_checked);
}

// the same check for every store at a decode replan: finds slots the KV cache wrote into
static void verify_all_stores() {
    std::vector<std::pair<store *, const ggml_tensor *>> stores;
    for (const auto & L : g_layers) {
        for (const auto & [w, s] : L.ws) {
            stores.push_back({s, w});
        }
    }
    size_t n = 0;
    const size_t n_bad = store_mismatches(stores, n);
    TIER_LOG("expert_tier: verify at a replan: %zu stores, %zu slots, %zu mismatches\n", stores.size(), n, n_bad);
}

static bool lend_verify_requested() {
    static const bool verify = getenv("LLAMA_EXPERT_LEND_VERIFY") && atoi(getenv("LLAMA_EXPERT_LEND_VERIFY")) != 0;
    return verify;
}

// restores regions that were written while lent; what: "a lent region" or the lender for the log
static void restore_returned_regions(const std::vector<lend_region *> & rs, const char * what) {
    if (rs.empty()) {
        return;
    }
    const bool verify = lend_verify_requested();
    size_t size = 0, n_stores = 0, n_checked = 0, n_bad_before = 0, n_bad = 0;
    for (lend_region * r : rs) {
        size_t n = 0;
        size     += r->size;
        n_stores += r->stores.size();
        n_bad_before += verify ? lend_region_mismatches(*r, n) : 0;
    }
    const double ms0 = g_lend_restore_ms;
    restore_lend_regions(rs);
    if (rs[0]->il < 0 && g_lend_restores <= 8) {
        TIER_LOG("expert_tier: restored %s of %.2f MiB in %.1f ms\n", what, size/(1024.0*1024.0), g_lend_restore_ms - ms0);
    }
    if (verify) {
        for (lend_region * r : rs) {
            size_t n = 0;
            n_bad     += lend_region_mismatches(*r, n);
            n_checked += n;
        }
        TIER_LOG("expert_tier: verify %s of %.2f MiB: %zu stores, %zu slots, %zu mismatches before the restore, %zu after\n",
                what, size/(1024.0*1024.0), n_stores, n_checked, n_bad_before, n_bad);
    }
}

static void lend_put(void * user, int slot, bool written) {
    std::vector<lend_region *> rs;
    for (auto & r : g_lend) {
        if (r.slot == slot && r.sched == (ggml_backend_sched_t) user) {
            rs.push_back(&r);
        }
    }
    if (written) {
        restore_returned_regions(rs, "a lent region");
    }
    for (lend_region * r : rs) {
        r->slot  = -1;
        r->sched = nullptr;
    }
}

// the compute buffer of a wide graph: store memory when an own buffer does not fit the free device memory
static ggml_backend_buffer_t compute_get(void * user, ggml_backend_buffer_type_t buft, size_t size) {
    if (!g_buffer_alias || !g_build_wide || !g_buf_gpu || buft != ggml_backend_buffer_get_type(g_buf_gpu)) {
        return nullptr;
    }
    static const size_t keep = [] {
        const char * e = getenv("LLAMA_EXPERT_LEND_COMPUTE_KEEP_MIB");
        return (size_t) (e ? std::max(atoi(e), 0) : 64) << 20;
    }();
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(ggml_backend_buft_get_device(buft), &free_vram, &total_vram);
    if (free_vram >= size + keep) {
        // small wide graphs (draft verify batches) keep an own buffer and cost no restore
        return nullptr;
    }
    size_t first = 0, last = 0;
    if (!find_free_run(size, true, first, last)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            TIER_LOG("expert_tier: no free run of stores of %.2f MiB for a compute buffer (%.2f MiB of device memory free)\n",
                    size/(1024.0*1024.0), free_vram/(1024.0*1024.0));
        }
        return nullptr;
    }
    char * base = g_lend[first].base;
    const size_t span = (size_t) (g_lend[last].base + g_lend[last].size - base);
    ggml_backend_buffer_t alias = g_buffer_alias(g_lend[first].buf, base, span);
    if (!alias) {
        return nullptr;
    }
    for (size_t i = first; i <= last; ++i) {
        g_lend[i].compute = alias;
    }
    g_compute_lends.push_back({alias, (ggml_backend_sched_t) user, false});
    if (g_compute_lend_count++ < 4) {
        TIER_LOG("expert_tier: %zu stores lend %.2f MiB to a compute buffer of %.2f MiB (%.2f MiB of device memory free)\n",
                last - first + 1, span/(1024.0*1024.0), size/(1024.0*1024.0), free_vram/(1024.0*1024.0));
    }
    return alias;
}

static void compute_put(void * user, ggml_backend_buffer_t buffer) {
    (void) user;
    for (size_t i = 0; i < g_compute_lends.size(); ++i) {
        if (g_compute_lends[i].alias != buffer) {
            continue;
        }
        for (auto & r : g_lend) {
            if (r.compute == buffer) {
                r.compute = nullptr;
                r.dirty   = r.dirty || g_compute_lends[i].written;
            }
        }
        g_compute_lends.erase(g_compute_lends.begin() + (ptrdiff_t) i);
        break;
    }
    ggml_backend_buffer_free(buffer);
}

// the schedulers synchronize and return their compute regions
static void reclaim_lent_compute() {
    while (!g_compute_lends.empty()) {
        const size_t n = g_compute_lends.size();
        ggml_backend_sched_compute_release(g_compute_lends.back().sched, true);
        GGML_ASSERT(g_compute_lends.size() < n);
    }
}

// stores a compute buffer overwrote and nobody holds now: restored before a graph reads or a write changes them
static void restore_dirty_regions() {
    std::vector<lend_region *> rs;
    for (auto & r : g_lend) {
        if (r.dirty && r.compute == nullptr && r.slot < 0) {
            rs.push_back(&r);
        }
    }
    restore_returned_regions(rs, "the stores lent to a compute buffer");
}

void note_compute(ggml_backend_sched_t sched) {
    for (auto & l : g_compute_lends) {
        if (l.sched == sched) {
            l.written = true;
        }
    }
}

// the scheduler synchronizes and returns its slots; the regions are restored before the caller's graph runs
static void reclaim_lent_regions() {
    for (auto & r : g_lend) {
        if (r.slot >= 0 && r.sched) {
            ggml_backend_sched_prefetch_release(r.sched);
        }
    }
}

static void reclaim_before_store_write() {
    finish_uploads(true);
    for (const auto & r : g_lend) {
        if (r.slot >= 0) {
            reclaim_lent_regions();
            break;
        }
    }
    reclaim_lent_compute();
    restore_dirty_regions();
}

// warm slots: copies still in flight from the last decode land and publish before a store is lent, so nothing
// writes into a lent region during the wide phase (wide graphs admit no warm experts)
static void drain_async_for_lend() {
    if (!g_prefetch_ready) {
        return;
    }
    for (;;) {
        bool busy = false;
        {
            std::lock_guard<std::mutex> lock(g_async_mutex);
            for (const auto & job : g_async_jobs) {
                busy = busy || (job.active && !job.completed);
            }
        }
        if (!busy) {
            break;
        }
        std::this_thread::yield();
    }
    poll_async_completions();
    for (auto & L : g_layers) {
        if (L.warm_enabled && L.warm_maps_dirty) {
            upload_warm_maps(L);
            warm_invariant_abort(L, "lend");
        }
    }
}

// a store read by a graph above LLAMA_EXPERT_TMAX (e.g. the rows of the last layer cut to the outputs) stays home
static void note_store_read(const store & s) {
    if (g_build_side) {
        g_side_reads = true;
        g_build_side = false;
        reclaim_lent_regions();
        reclaim_lent_compute();
        restore_dirty_regions();
    }
    if (!g_build_wide || g_lend.empty()) {
        return;
    }
    for (auto & r : g_lend) {
        if (r.excluded) {
            continue;
        }
        for (const auto & rs : r.stores) {
            if (rs.first == &s) {
                if (r.slot >= 0 && r.sched) {
                    ggml_backend_sched_prefetch_release(r.sched);
                }
                r.excluded = true;
                if (r.compute) {
                    // the graph being built is not allocated yet: its compute buffer is placed again, elsewhere
                    for (const auto & l : g_compute_lends) {
                        if (l.alias == r.compute) {
                            ggml_backend_sched_compute_release(l.sched, true);
                            break;
                        }
                    }
                }
                if (r.dirty && r.compute == nullptr && r.slot < 0) {
                    restore_lend_regions({&r});
                }
                TIER_LOG("expert_tier: layer %d is read by graphs above LLAMA_EXPERT_TMAX, its region is not lent\n", s.il);
                break;
            }
        }
    }
}

void begin_ubatch(uint32_t n_tokens, bool mtp) {
    g_build_n_tokens = n_tokens;
    const bool wide = n_tokens > (uint32_t) g_tmax;
    if (!wide) {
        kv_layers_fill();
    }
    // full-layer lending (LLAMA_EXPERT_HOT_SET) keeps its split-time hand-back unchanged
    if (!lend_partial_requested()) {
        return;
    }
    if (wide) {
        finish_uploads(true); // the stores may be lent now
    }
    if (wide && !g_build_wide && !g_lend.empty()) {
        drain_async_for_lend();
    }
    g_build_wide = wide;
    static const bool mtp_keep = [] {
        const char * e = getenv("LLAMA_EXPERT_LEND_MTP_KEEP");
        return e && atoi(e) != 0;
    }();
    g_build_side = mtp_keep && mtp && !wide && !g_side_reads;
    if (!g_build_wide && !g_build_side) {
        reclaim_lent_regions();
        reclaim_lent_compute();
        restore_dirty_regions();
    }
}

void attach_prefetch_provider(ggml_backend_sched_t sched) {
    if (!sched) {
        return;
    }
    llama_expert_pages::attach_reader(sched);
    if (lend_partial_requested()) {
        // the regions appear once the tier is fitted, after the compute buffers are reserved
        ggml_backend_sched_set_prefetch_provider(sched, lend_get, lend_put, sched);
        ggml_backend_sched_set_prefetch_borrow_only(sched, true);
        if (lend_compute_requested()) {
            ggml_backend_sched_set_compute_provider(sched, compute_get, compute_put, sched);
        }
    } else if (!g_lend.empty()) {
        ggml_backend_sched_set_prefetch_provider(sched, lend_get, lend_put, sched);
    }
}

void init(const llama_model & model) {
    // libllama's architecture and state tests create several unrelated model
    // contexts in one process. The tier owns process-wide caches, so it must
    // not attach implicitly to those direct API contexts. CLI/common users
    // keep the zero-config -cmoe default via configure_enabled(true), while an
    // explicit LLAMA_EXPERT_* control remains a supported direct opt-in.
    if (!g_configured_enabled && !explicitly_requested_by_env()) {
        return;
    }
    llama_expert_lookahead::init(model);
    if (!g_layers.empty()) {
        return; // already initialized
    }
    char model_desc[256] = {};
    llama_model_desc(&model, model_desc, sizeof(model_desc));
    g_model_desc = model_desc;

    const char * env_s   = getenv("LLAMA_EXPERT_S");
    const char * env_hot = getenv("LLAMA_EXPERT_HOT");
    const char * env_placement = getenv("LLAMA_EXPERT_PLACEMENT");
    // BailingMoE3 (Ling-3.0) is KDA+MLA+MoE. Default Qwen-style S auto-fit remaps
    // every expert tensor and can stall on 6 GiB. Require an explicit opt-in.
    if (model.arch == LLM_ARCH_BAILINGMOE3 &&
            !(env_s && env_s[0]) && !(env_hot && env_hot[0]) && !(env_placement && env_placement[0])) {
        TIER_LOG("%s: expert auto-fit skipped for bailingmoe3; set LLAMA_EXPERT_S or LLAMA_EXPERT_HOT to enable\n",
                __func__);
        return;
    }
    if (const char * e = getenv("LLAMA_EXPERT_ADAPT")) {
        g_adapt = atoi(e) != 0;
    } else {
        g_adapt = true; // Auto-fit and online adaptation ON by default
    }
    if (const char * interval = getenv("LLAMA_EXPERT_ADAPT_INTERVAL")) {
        if (!strcmp(interval, "request")) {
            g_adapt_interval = adapt_interval::request;
        } else if (!strcmp(interval, "graph")) {
            g_adapt_interval = adapt_interval::graph;
        } else {
            TIER_LOG("%s: invalid LLAMA_EXPERT_ADAPT_INTERVAL='%s'; expected request or graph\n",
                    __func__, interval);
            return;
        }
    }
    if (g_mtp_n > 0 && g_adapt_interval == adapt_interval::graph) {
        g_adapt_interval = adapt_interval::request;
        TIER_LOG("%s: MTP-%d forces LLAMA_EXPERT_ADAPT_INTERVAL=request\n", __func__, g_mtp_n);
    }
    if (const char * cuda_graphs = getenv("LLAMA_EXPERT_ADAPT_CUDA_GRAPHS")) {
        int value = 0;
        if (!parse_nonnegative_int(cuda_graphs, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_ADAPT_CUDA_GRAPHS='%s'; expected 0 or 1\n",
                    __func__, cuda_graphs);
            return;
        }
        g_adapt_cuda_graphs_experimental = value == 1;
    }
    if (g_adapt && (!g_adapt_cuda_graphs_experimental || getenv("GGML_CUDA_DISABLE_GRAPHS"))) {
        if (!getenv("GGML_CUDA_DISABLE_GRAPHS")) {
#if defined(_WIN32)
            _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
            setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
        }
        g_mutable_disabled_cuda_graphs = true;
        TIER_LOG("%s: CUDA graph capture/reuse disabled for mutable expert weights after a reproduced post-repin failure\n",
                __func__);
    } else if (g_adapt) {
        TIER_LOG("%s: WARNING CUDA graph caching remains enabled during repinning by explicit diagnostic opt-in\n",
                __func__);
    }
    if (const char * e = getenv("LLAMA_EXPERT_STATIC_NO_SYNC")) {
        int value = 0;
        if (!parse_nonnegative_int(e, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_STATIC_NO_SYNC='%s'; static no-sync disabled\n", __func__, e);
        } else {
            g_static_no_sync_requested = value == 1;
        }
    }

    bool manual_S = false;
    if (env_s) {
        g_S = std::max(0, atoi(env_s));
        manual_S = (env_s != nullptr);
    }

    if (const char * e = getenv("LLAMA_EXPERT_TMAX")) {
        g_tmax = std::max(0, atoi(e));
    }
    g_replan_max = 0;
    g_replan_tokens = 0;
    g_replan_first = true;
    g_replan_min_tokens = 128;
    g_replan_ubatch = 32;
    g_replan_decode_interval = 0;
    g_replan_first_margin = 0.0f;
    g_replan_margin = 0.0f;
    if (const char * e = getenv("LLAMA_EXPERT_PROMPT_REPLAN")) {
        if (!parse_nonnegative_int(e, g_replan_max)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PROMPT_REPLAN='%s'; expected >= 0\n", __func__, e);
            g_replan_max = 0;
        }
    }
    if (const char * e = getenv("LLAMA_EXPERT_PROMPT_REPLAN_MIN_TOKENS")) {
        if (!parse_nonnegative_int(e, g_replan_min_tokens)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PROMPT_REPLAN_MIN_TOKENS='%s'; expected >= 0\n", __func__, e);
            g_replan_min_tokens = 128;
        }
    }
    g_replan_seed_weight = 0.0f;
    if (const char * e = getenv("LLAMA_EXPERT_PROMPT_REPLAN_SEED_WEIGHT")) {
        if (!parse_ascii_float(e, g_replan_seed_weight, 0.0f, 1000.0f)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PROMPT_REPLAN_SEED_WEIGHT='%s'; expected 0..1000\n", __func__, e);
            g_replan_seed_weight = 0.0f;
        }
    }
    g_replan_trace = output_env_enabled("LLAMA_EXPERT_PROMPT_REPLAN_TRACE");
    if (const char * e = getenv("LLAMA_EXPERT_DECODE_REPLAN_INTERVAL")) {
        if (!parse_nonnegative_int(e, g_replan_decode_interval)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_DECODE_REPLAN_INTERVAL='%s'; expected >= 0\n", __func__, e);
            g_replan_decode_interval = 0;
        }
    }
    if (g_replan_max > 0 && g_replan_decode_interval > 0) {
        auto margin = [](const char * name, float fallback) {
            const char * e = getenv(name);
            float value;
            if (e && parse_ascii_float(e, value, 0.0f, 1.0f)) {
                return value;
            }
            if (e) {
                TIER_LOG("expert_tier: invalid %s='%s'; expected 0..1\n", name, e);
            }
            return fallback;
        };
        g_replan_margin = margin("LLAMA_EXPERT_DECODE_REPLAN_MARGIN", 0.0f);
        g_replan_first_margin = margin("LLAMA_EXPERT_DECODE_REPLAN_FIRST_MARGIN", g_replan_margin);
        g_replan_keep = margin("LLAMA_EXPERT_DECODE_REPLAN_KEEP", 1.0f);
        g_replan_async = 0;
        if (const char * e = getenv("LLAMA_EXPERT_DECODE_REPLAN_ASYNC")) {
            if (!parse_nonnegative_int(e, g_replan_async)) {
                TIER_LOG("expert_tier: invalid LLAMA_EXPERT_DECODE_REPLAN_ASYNC='%s'; expected >= 0\n", e);
                g_replan_async = 0;
            }
        }
        g_replan_payback = 0.0f;
        const char * payback = getenv("LLAMA_EXPERT_DECODE_REPLAN_PAYBACK");
        if (payback && !parse_ascii_float(payback, g_replan_payback, 0.0f, 1000.0f)) {
            TIER_LOG("expert_tier: invalid LLAMA_EXPERT_DECODE_REPLAN_PAYBACK='%s'; expected 0..1000\n", payback);
            g_replan_payback = 0.0f;
        }
    } else {
        g_replan_decode_interval = 0;
    }
    g_replan_pages = 1;
    if (const char * e = getenv("LLAMA_EXPERT_PROMPT_REPLAN_PAGES")) {
        if (!parse_nonnegative_int(e, g_replan_pages) || g_replan_pages > 2) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PROMPT_REPLAN_PAGES='%s'; expected 0..2\n", __func__, e);
            g_replan_pages = 1;
        }
    }
    if (const char * e = getenv("LLAMA_EXPERT_PROMPT_REPLAN_UBATCH")) {
        if (!parse_nonnegative_int(e, g_replan_ubatch) || g_replan_ubatch < 2) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PROMPT_REPLAN_UBATCH='%s'; expected >= 2\n", __func__, e);
            g_replan_ubatch = 32;
        }
    }
    if (const char * e = getenv("LLAMA_EXPERT_VRAM_RESERVE_MIB")) {
        if (!parse_nonnegative_int(e, g_vram_reserve_mib) || g_vram_reserve_mib > 65536) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_VRAM_RESERVE_MIB='%s'; expected 0..65536\n", __func__, e);
            return;
        }
    }

    bool warm_requested = false;
    if (const char * e = getenv("LLAMA_EXPERT_WARM_SLOTS")) {
        if (!strcmp(e, "auto")) {
            g_warm_auto = true;
            warm_requested = true;
        } else if (!parse_nonnegative_int(e, g_W)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_WARM_SLOTS='%s'; warm cache disabled\n", __func__, e);
            g_W = 0;
        } else {
            warm_requested = g_W > 0;
        }
    }
    if (warm_requested) {
        if (const char * e = getenv("LLAMA_EXPERT_WARM_AUTO_MAX")) {
            if (!parse_nonnegative_int(e, g_warm_auto_max) || g_warm_auto_max < 1 || g_warm_auto_max > 4096) {
                TIER_LOG("%s: invalid LLAMA_EXPERT_WARM_AUTO_MAX='%s'; expected 1..4096\n", __func__, e);
                return;
            }
        }
        const char * policy = getenv("LLAMA_EXPERT_WARM_POLICY");
        if (policy && strcmp(policy, "lru")) {
            TIER_LOG("%s: unsupported LLAMA_EXPERT_WARM_POLICY='%s'; warm cache disabled\n", __func__, policy);
            warm_requested = false;
            g_warm_auto = false;
            g_W = 0;
        }
        const char * reset = getenv("LLAMA_EXPERT_WARM_RESET");
        if (reset && strcmp(reset, "request") && strcmp(reset, "persistent")) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_WARM_RESET='%s'; warm cache disabled\n", __func__, reset);
            warm_requested = false;
            g_warm_auto = false;
            g_W = 0;
        } else {
            g_warm_reset_request = !reset || !strcmp(reset, "request");
        }
        const char * admission = getenv("LLAMA_EXPERT_WARM_ADMISSION");
        if (!admission || !strcmp(admission, "immediate")) {
            g_warm_admission = warm_admission_mode::immediate;
        } else if (!strcmp(admission, "second-hit")) {
            g_warm_admission = warm_admission_mode::second_hit;
        } else if (!strcmp(admission, "frequency")) {
            g_warm_admission = warm_admission_mode::frequency;
        } else {
            TIER_LOG("%s: unsupported LLAMA_EXPERT_WARM_ADMISSION='%s'; warm cache disabled\n", __func__, admission);
            warm_requested = false;
            g_warm_auto = false;
            g_W = 0;
        }
        if (const char * e = getenv("LLAMA_EXPERT_WARM_ADMISSION_WINDOW")) {
            if (!parse_nonnegative_int(e, g_warm_admission_window) || g_warm_admission_window == 0) {
                TIER_LOG("%s: invalid LLAMA_EXPERT_WARM_ADMISSION_WINDOW='%s'; warm cache disabled\n", __func__, e);
                warm_requested = false;
                g_warm_auto = false;
                g_W = 0;
            }
        }
        if (const char * e = getenv("LLAMA_EXPERT_WARM_REPLACE_RATIO")) {
            if (!parse_ascii_float(e, g_warm_replace_ratio, 1.0f, 8.0f)) {
                TIER_LOG("%s: invalid LLAMA_EXPERT_WARM_REPLACE_RATIO='%s'; expected 1..8; warm cache disabled\n",
                        __func__, e);
                warm_requested = false;
                g_warm_auto = false;
                g_W = 0;
            }
        }
        int prefetch = 0;
        if (const char * e = getenv("LLAMA_EXPERT_WARM_PREFETCH")) {
            if (!parse_nonnegative_int(e, prefetch) || prefetch > 1) {
                TIER_LOG("%s: invalid LLAMA_EXPERT_WARM_PREFETCH='%s'; warm cache disabled\n", __func__, e);
                warm_requested = false;
                g_warm_auto = false;
                g_W = 0;
            }
        }
        g_prefetch_requested = warm_requested && prefetch == 1;
        if (g_prefetch_requested) {
            if (const char * e = getenv("LLAMA_EXPERT_PREFETCH_STREAMS")) {
                if (!parse_nonnegative_int(e, g_prefetch_streams) || g_prefetch_streams != 1) {
                    TIER_LOG("%s: LLAMA_EXPERT_PREFETCH_STREAMS='%s' is unsupported; exactly one stream is required; warm cache disabled\n",
                            __func__, e);
                    warm_requested = false;
                    g_warm_auto = false;
                    g_W = 0;
                }
            }
            if (const char * e = getenv("LLAMA_EXPERT_PREFETCH_MAX_INFLIGHT")) {
                if (!parse_nonnegative_int(e, g_prefetch_max_inflight) ||
                        g_prefetch_max_inflight < 1 || g_prefetch_max_inflight > 64) {
                    TIER_LOG("%s: invalid LLAMA_EXPERT_PREFETCH_MAX_INFLIGHT='%s'; expected 1..64; warm cache disabled\n",
                            __func__, e);
                    warm_requested = false;
                    g_warm_auto = false;
                    g_W = 0;
                }
            }
            if (!warm_requested) {
                g_prefetch_requested = false;
            }
        } else if (getenv("LLAMA_EXPERT_PREFETCH_STREAMS") || getenv("LLAMA_EXPERT_PREFETCH_MAX_INFLIGHT")) {
            TIER_LOG("%s: prefetch stream/inflight settings ignored because LLAMA_EXPERT_WARM_PREFETCH is not 1\n", __func__);
        }
        if (!warm_requested) {
            g_prefetch_requested = false;
        }
    }
    const bool warm_config_requested = warm_requested;
    if (const char * bw_path = getenv("LLAMA_EXPERT_BW_PROFILE")) {
        if (bw_path[0] && strcmp(bw_path, "0") != 0) {
            std::ifstream in(bw_path);
            std::string text;
            if (!in) {
                TIER_LOG("%s: LLAMA_EXPERT_BW_PROFILE='%s' is not readable; ignoring\n", __func__, bw_path);
            } else {
                text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                std::string recommended;
                float q_star = -1.0f;
                if (!parse_bw_profile(text, recommended, q_star)) {
                    TIER_LOG("%s: LLAMA_EXPERT_BW_PROFILE='%s' is not a llama-wackmall-expert-bw-v1 profile; ignoring\n",
                            __func__, bw_path);
                } else {
                    TIER_LOG("%s: bandwidth profile %s recommended=%s q_star=%.3f\n",
                            __func__, bw_path, recommended.c_str(), q_star);
                    g_q_star = q_star;
                    if (recommended == "cpu-heavy" && warm_requested) {
                        if (warm_keep_on_cpu_heavy(q_star)) {
                            TIER_LOG("%s: cpu-heavy profile keeps W with q*=%.3f admit cap (PCIe fill is slower than CPU cold)\n",
                                    __func__, q_star);
                        } else {
                            TIER_LOG("%s: cpu-heavy profile disables warm cache (PCIe fill is slower than CPU cold)\n",
                                    __func__);
                            warm_requested = false;
                            g_warm_auto = false;
                            g_W = 0;
                            g_prefetch_requested = false;
                        }
                    }
                }
            }
        }
    }
    if (warm_requested && g_mtp_n > 0 && g_warm_mtp_guarded) {
        TIER_LOG("%s: warm cache guarded off for MTP-%d after deterministic mismatch; fixed hot tier remains enabled\n",
                __func__, g_mtp_n);
        warm_requested = false;
        g_warm_auto = false;
        g_W = 0;
        g_prefetch_requested = false;
    }
    const bool stats_enabled = output_env_enabled("LLAMA_EXPERT_STATS");
    const bool usage_enabled = output_env_enabled("LLAMA_EXPERT_USAGE");
    const bool json_stats_enabled = output_env_enabled("LLAMA_EXPERT_STATS_JSON");
    if (usage_enabled) {
        g_usage_path = getenv("LLAMA_EXPERT_USAGE");
        if (const char * checkpoint = getenv("LLAMA_EXPERT_USAGE_CHECKPOINT")) {
            if (!strcmp(checkpoint, "request")) {
                g_usage_checkpoint_request = true;
            } else if (!strcmp(checkpoint, "exit")) {
                g_usage_checkpoint_request = false;
            } else {
                TIER_LOG("%s: invalid LLAMA_EXPERT_USAGE_CHECKPOINT='%s'; expected request or exit\n",
                        __func__, checkpoint);
                return;
            }
        }
    } else if (getenv("LLAMA_EXPERT_USAGE_CHECKPOINT")) {
        TIER_LOG("%s: LLAMA_EXPERT_USAGE_CHECKPOINT is ignored because LLAMA_EXPERT_USAGE is disabled\n", __func__);
    }
    if (const char * timing = getenv("LLAMA_EXPERT_TIMING")) {
        int value = 0;
        if (!parse_nonnegative_int(timing, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_TIMING='%s'; expected 0 or 1\n", __func__, timing);
            return;
        }
        g_timing_enabled = value == 1;
    }
    if (const char * chunk = getenv("LLAMA_EXPERT_CPU_CHUNK")) {
        if (!parse_nonnegative_int(chunk, g_cpu_single_row_chunk) ||
                g_cpu_single_row_chunk < 16 || g_cpu_single_row_chunk > 256 ||
                (g_cpu_single_row_chunk & (g_cpu_single_row_chunk - 1)) != 0) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_CHUNK='%s'; expected a power of two in 16..256\n",
                    __func__, chunk);
            return;
        }
    }
    if (const char * parallel = getenv("LLAMA_EXPERT_CPU_ACT_PARALLEL")) {
        int value = 0;
        if (!parse_nonnegative_int(parallel, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_ACT_PARALLEL='%s'; expected 0 or 1\n",
                    __func__, parallel);
            return;
        }
        g_cpu_parallel_activation = value == 1;
    }
    if (const char * pipeline = getenv("LLAMA_EXPERT_CPU_PIPELINE")) {
        int value = 0;
        if (!parse_nonnegative_int(pipeline, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_PIPELINE='%s'; expected 0 or 1\n",
                    __func__, pipeline);
            return;
        }
        g_cpu_expert_pipeline = value == 1;
    }
    if (const char * async = getenv("LLAMA_EXPERT_CPU_ASYNC")) {
        int value = 0;
        if (!parse_nonnegative_int(async, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_ASYNC='%s'; expected 0 or 1\n",
                    __func__, async);
            return;
        }
        g_cpu_async = value == 1;
    }
    if (const char * cold_first = getenv("LLAMA_EXPERT_COLD_FIRST")) {
        int value = 0;
        if (!parse_nonnegative_int(cold_first, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_COLD_FIRST='%s'; expected 0 or 1\n",
                    __func__, cold_first);
            return;
        }
        g_cold_first = value == 1;
    }
    if (const char * prefetch = getenv("LLAMA_EXPERT_CPU_DOWN_PREFETCH")) {
        if (!parse_nonnegative_int(prefetch, g_cpu_down_prefetch) || g_cpu_down_prefetch > 8) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_DOWN_PREFETCH='%s'; expected 0..8\n",
                    __func__, prefetch);
            return;
        }
    }
    if (const char * reuse = getenv("LLAMA_EXPERT_CPU_REUSE_ROWS")) {
        int value = 0;
        if (!parse_nonnegative_int(reuse, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_REUSE_ROWS='%s'; expected 0 or 1\n",
                    __func__, reuse);
            return;
        }
        g_cpu_reuse_rows = value == 1;
    }
    if (const char * multi = getenv("LLAMA_EXPERT_CPU_MULTI_ROW")) {
        int value = 0;
        if (!parse_nonnegative_int(multi, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_MULTI_ROW='%s'; expected 0 or 1\n",
                    __func__, multi);
            return;
        }
        g_cpu_multi_row = value == 1;
    }
    if (const char * fused = getenv("LLAMA_EXPERT_CPU_FUSED_GATE_UP")) {
        int value = 0;
        if (!parse_nonnegative_int(fused, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_CPU_FUSED_GATE_UP='%s'; expected 0 or 1\n",
                    __func__, fused);
            return;
        }
        g_cpu_fused_gate_up = value == 1;
    }
    if (const char * shared = getenv("LLAMA_EXPERT_SHARED_HOT_IDS")) {
        int value = 0;
        if (!parse_nonnegative_int(shared, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_SHARED_HOT_IDS='%s'; expected 0 or 1\n",
                    __func__, shared);
            return;
        }
        g_shared_hot_ids = value == 1;
    }
    if (const char * skip = getenv("LLAMA_EXPERT_SKIP_SENTINEL")) {
        int value = 0;
        if (!parse_nonnegative_int(skip, value) || value > 1) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_SKIP_SENTINEL='%s'; expected 0 or 1\n",
                    __func__, skip);
            return;
        }
        g_skip_sentinel = value == 1;
    }
    if (const char * tail = getenv("LLAMA_EXPERT_TAIL_SKIP")) {
        if (!parse_nonnegative_int(tail, g_tail_skip) || g_tail_skip > 63) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_TAIL_SKIP='%s'; expected 0..63\n", __func__, tail);
            g_tail_skip = 0;
        }
    }
    if (const char * prefetch = getenv("LLAMA_EXPERT_PAGE_PREFETCH")) {
        if (!parse_nonnegative_int(prefetch, g_page_prefetch_top_m) || g_page_prefetch_top_m > 64) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PAGE_PREFETCH='%s'; expected 0..64\n", __func__, prefetch);
            g_page_prefetch_top_m = 0;
        }
    }
    if (const char * max_tokens = getenv("LLAMA_EXPERT_PAGE_PREFETCH_MAX_TOKENS")) {
        if (!parse_nonnegative_int(max_tokens, g_page_prefetch_max_tokens)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PAGE_PREFETCH_MAX_TOKENS='%s'; expected >= 0\n", __func__, max_tokens);
            g_page_prefetch_max_tokens = -1;
        }
    }
    ggml_cpu_moe_set_single_row_chunk(g_cpu_single_row_chunk);
    ggml_cpu_moe_set_parallel_activation(g_cpu_parallel_activation);
    ggml_cpu_moe_set_expert_pipeline(g_cpu_expert_pipeline);
    ggml_cpu_moe_set_down_prefetch(g_cpu_down_prefetch);
    ggml_cpu_moe_set_reuse_rows(g_cpu_reuse_rows);
    ggml_cpu_moe_set_multi_row(g_cpu_multi_row);
    ggml_cpu_moe_set_fused_gate_up(g_cpu_fused_gate_up);
    ggml_cpu_moe_set_tail_skip(g_tail_skip);
    if (g_tail_skip > 0) {
        TIER_LOG("%s: tail skip: cold experts routed only at top-k rank >= %d are skipped (changes output)\n",
                __func__, g_tail_skip);
    }
    ggml_cpu_moe_set_async(g_cpu_async);
    ggml_cpu_moe_async_stats_reset();
    ggml_cpu_moe_profile_reset();
    ggml_cpu_moe_profile_enable(g_timing_enabled);
    if (g_timing_enabled && !stats_enabled && !json_stats_enabled) {
        TIER_LOG("%s: LLAMA_EXPERT_TIMING is enabled without a stats output path\n", __func__);
    }
    if (const char * mode = getenv("LLAMA_EXPERT_USAGE_MODE")) {
        if (!strcmp(mode, "cumulative")) {
            g_usage_mode = expert_usage_mode::cumulative;
        } else if (!strcmp(mode, "session")) {
            g_usage_mode = expert_usage_mode::session;
        } else {
            TIER_LOG("%s: invalid LLAMA_EXPERT_USAGE_MODE='%s'; expected cumulative or session\n", __func__, mode);
            return;
        }
        if (!usage_enabled) {
            TIER_LOG("%s: LLAMA_EXPERT_USAGE_MODE is ignored because LLAMA_EXPERT_USAGE is disabled\n", __func__);
        }
    }

    const int n_layer  = model.hparams.n_layer();
    const int n_expert = model.hparams.n_expert;

    std::vector<std::vector<std::pair<int64_t, int32_t>>> heat;
    if (env_hot && env_hot[0] && !parse_heat_csv(env_hot, n_layer, n_expert, heat)) {
        return;
    }
    if (const char * env_hot_set = getenv("LLAMA_EXPERT_HOT_SET"); env_hot_set && env_hot_set[0]) {
        if ((env_hot && env_hot[0]) || (env_placement && env_placement[0]) || manual_S) {
            TIER_LOG("%s: LLAMA_EXPERT_HOT_SET excludes LLAMA_EXPERT_HOT, LLAMA_EXPERT_PLACEMENT and LLAMA_EXPERT_S\n", __func__);
            return;
        }
        if (g_adapt || warm_config_requested) {
            TIER_LOG("%s: LLAMA_EXPERT_HOT_SET is static: set LLAMA_EXPERT_ADAPT=0 and no warm slots\n", __func__);
            return;
        }
        int n_layer_phys = 0;
        for (int il = 0; il < n_layer; ++il) {
            n_layer_phys = std::max(n_layer_phys, (int) model.hparams.loop_layer(il) + 1);
        }
        if (!parse_hot_set_csv(env_hot_set, n_layer_phys, n_expert, g_hot_set)) {
            return;
        }
        g_hot_set_mode = true;
    }
    if (env_placement && env_placement[0]) {
        if (!env_hot || !env_hot[0]) {
            TIER_LOG("%s: LLAMA_EXPERT_PLACEMENT requires LLAMA_EXPERT_HOT for expert rankings\n", __func__);
            return;
        }
        if (manual_S) {
            TIER_LOG("%s: LLAMA_EXPERT_PLACEMENT and LLAMA_EXPERT_S are mutually exclusive\n", __func__);
            return;
        }
        if (g_adapt || warm_config_requested) {
            TIER_LOG("%s: variable placement currently requires LLAMA_EXPERT_ADAPT=0 and no warm slots\n", __func__);
            return;
        }
        std::string placement_error;
        if (!llama_expert_placement::parse_manifest(
                    env_placement, n_layer, n_expert, g_placement, placement_error)) {
            TIER_LOG("%s: invalid LLAMA_EXPERT_PLACEMENT: %s\n", __func__, placement_error.c_str());
            return;
        }
        if (g_placement.model_architecture != model.arch_name()) {
            TIER_LOG("%s: placement architecture '%s' does not match loaded model '%s'\n",
                    __func__, g_placement.model_architecture.c_str(), model.arch_name().c_str());
            return;
        }
        std::string profile_digest;
        if (!llama_expert_placement::sha256_file(env_hot, profile_digest, placement_error)) {
            TIER_LOG("%s: cannot validate placement profile: %s\n", __func__, placement_error.c_str());
            return;
        }
        if (profile_digest != g_placement.profile_sha256) {
            TIER_LOG("%s: placement profile SHA-256 %s does not match LLAMA_EXPERT_HOT %s\n",
                    __func__, g_placement.profile_sha256.c_str(), profile_digest.c_str());
            return;
        }
        g_variable_placement = true;
    }
    if (stats_enabled || usage_enabled || json_stats_enabled || g_cpu_async || g_tail_skip > 0 ||
            getenv("LLAMA_EXPERT_FAULT_STATS")) {
        atexit(dump_stats);
    }

    // Prefer the device that actually owns every base layer.  A binary may
    // contain several GPU backends (for example CUDA + Vulkan), in which case
    // ggml_backend_dev_by_type() returns the first registered GPU rather than
    // necessarily the device selected with --device.  Allocating the .hot
    // tensors on that unrelated device makes a single-device Vulkan model
    // fail graph allocation.  Mixed-device models still use the historical
    // first-GPU behavior until hot storage is made per-layer/per-device.
    ggml_backend_dev_t dev = nullptr;
    bool uniform_layer_device = n_layer > 0;
    for (int il = 0; il < n_layer; ++il) {
        ggml_backend_dev_t layer_dev = model.dev_layer(il);
        const auto layer_dev_type = layer_dev ? ggml_backend_dev_type(layer_dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if (!layer_dev || (layer_dev_type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                           layer_dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            uniform_layer_device = false;
            break;
        }
        if (!dev) {
            dev = layer_dev;
        } else if (dev != layer_dev) {
            uniform_layer_device = false;
            break;
        }
    }
    if (!uniform_layer_device) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        }
    }
    if (!dev) {
        TIER_LOG("%s: expert tiering disabled (no GPU device found)\n", __func__);
        return;
    }
    TIER_LOG("%s: expert hot storage device: %s%s\n", __func__,
            ggml_backend_dev_name(dev), uniform_layer_device ? " (uniform layer device)" : " (mixed-device fallback)");

    // Calculate per-expert slot memory size across all layers for Auto-Fit
    size_t bytes_per_slot_all_layers = 0;
    std::vector<size_t> bytes_per_slot_by_layer(n_layer, 0);
    size_t max_layer_staging_bytes = 0;
    int n_tensors = 0;
    for (int il = 0; il < n_layer; il++) {
        const llama_layer & l = model.layers[il];
        size_t layer_staging_bytes = 0;
        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            if (w && ggml_backend_buffer_is_host(w->buffer) && tier_canon(w) == w) {
                n_tensors++;
                if (n_expert > 0) {
                    const size_t slice = ggml_nbytes(w) / n_expert;
                    bytes_per_slot_all_layers += slice;
                    bytes_per_slot_by_layer[il] += slice;
                    if (w->ne[3] == 1 && (int) w->ne[2] == n_expert) {
                        layer_staging_bytes += slice;
                    }
                }
            }
        }
        max_layer_staging_bytes = std::max(max_layer_staging_bytes, layer_staging_bytes);
    }

    if (n_tensors == 0) {
        TIER_LOG("%s: expert tiering disabled (no host expert weights found)\n", __func__);
        return;
    }

    // Reserve memory for the CUDA runtime, display, alignment and graph-capture
    // buffers that allocate after this sizing. The default is 512 MiB because
    // 300 MiB caused capture OOM on the original 6 GiB test card.
    const size_t safety_buffer = (size_t) g_vram_reserve_mib*1024*1024;
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(dev, &free_vram, &total_vram);
    const size_t usable_vram = (free_vram > safety_buffer) ? (free_vram - safety_buffer) : 0;

    if (g_variable_placement) {
        uint64_t fixed_bytes = 0;
        uint64_t sentinel_bytes = 0;
        int min_slots = n_expert;
        int max_slots = 0;
        for (int il = 0; il < n_layer; ++il) {
            const auto & config = g_placement.layers[il];
            if (config.slot_bytes != bytes_per_slot_by_layer[il]) {
                TIER_LOG("%s: placement layer %d slot bytes %llu do not match loaded tensor bytes %zu\n",
                        __func__, il, (unsigned long long) config.slot_bytes, bytes_per_slot_by_layer[il]);
                return;
            }
            fixed_bytes += (uint64_t) config.fixed_slots*config.slot_bytes;
            sentinel_bytes += config.slot_bytes;
            min_slots = std::min(min_slots, config.fixed_slots);
            max_slots = std::max(max_slots, config.fixed_slots);
        }
        if (fixed_bytes != g_placement.fixed_bytes_used || sentinel_bytes != g_placement.sentinel_bytes) {
            TIER_LOG("%s: placement byte totals changed after model load\n", __func__);
            return;
        }
        const uint64_t required = fixed_bytes + sentinel_bytes;
        // Match the established fixed-S autofit contract: the configured hot
        // budget must fit after the safety reserve, while the one sentinel per
        // layer must at least fit in actual free memory. This preserves exact
        // byte parity with a proven uniform S configuration. Report when the
        // sentinels consume part of the conservative reserve.
        if (fixed_bytes > usable_vram || required > free_vram) {
            TIER_LOG("%s: variable placement requires %.2f MiB fixed + %.2f MiB sentinels; %.2f MiB fixed-budget and %.2f MiB physical free VRAM are available\n",
                    __func__, (double) fixed_bytes/(1024.0*1024.0),
                    (double) sentinel_bytes/(1024.0*1024.0),
                    (double) usable_vram/(1024.0*1024.0),
                    (double) free_vram/(1024.0*1024.0));
            return;
        }
        if (required > usable_vram) {
            TIER_LOG("%s: variable placement sentinels consume %.2f MiB of the conservative VRAM reserve\n",
                    __func__, (double) (required - usable_vram)/(1024.0*1024.0));
        }
        g_S = max_slots;
        TIER_LOG("%s: variable placement validated: %d total fixed slots, range %d..%d, %.2f MiB fixed + %.2f MiB sentinels\n",
                __func__, std::accumulate(g_placement.layers.begin(), g_placement.layers.end(), 0,
                    [](int total, const auto & layer) { return total + layer.fixed_slots; }),
                min_slots, max_slots, (double) fixed_bytes/(1024.0*1024.0),
                (double) sentinel_bytes/(1024.0*1024.0));
    }

    if (g_hot_set_mode) {
        // each physical weight once: its pinned experts plus the zero sentinel
        size_t need = 0;
        int n_pinned = 0, max_set = 0;
        for (int il = 0; il < n_layer; ++il) {
            const llama_layer & l = model.layers[il];
            const auto & set = g_hot_set[model.hparams.loop_layer(il)];
            if (set.empty()) {
                continue;
            }
            bool owner = false;
            for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
                if (w && ggml_backend_buffer_is_host(w->buffer) && tier_canon(w) == w &&
                        w->ne[3] == 1 && (int) w->ne[2] == n_expert) {
                    need += (set.size() + 1)*(ggml_nbytes(w)/n_expert);
                    owner = true;
                }
            }
            if (owner) {
                n_pinned += (int) set.size();
                max_set = std::max(max_set, (int) set.size());
            }
        }
        if (need > usable_vram) {
            TIER_LOG("%s: hot set needs %.2f MiB, %.2f MiB usable (LLAMA_EXPERT_VRAM_RESERVE_MIB %d)\n", __func__,
                    need/(1024.0*1024.0), usable_vram/(1024.0*1024.0), g_vram_reserve_mib);
            return;
        }
        g_S = max_set;
        TIER_LOG("%s: hot set: %d experts pinned on host-weight layers, %.2f MiB\n", __func__, n_pinned, need/(1024.0*1024.0));
    }

    if (!g_hot_set_mode && !g_variable_placement && !manual_S && bytes_per_slot_all_layers > 0 && !warm_requested) {
        if (usable_vram >= bytes_per_slot_all_layers) {
            int autofit_s = (int) (usable_vram / bytes_per_slot_all_layers);
            g_S = std::clamp(autofit_s, 1, n_expert);
            TIER_LOG("%s: AUTO-FIT ENGINE -> set S = %d (Free VRAM: %.2f / %.2f GB, per-slot size: %.2f MB, total experts: %d)\n",
                           __func__, g_S, (double)free_vram / (1024.0*1024.0*1024.0),
                           (double)total_vram / (1024.0*1024.0*1024.0),
                           (double)bytes_per_slot_all_layers / (1024.0*1024.0), n_expert);
        } else {
            g_S = 0;
            TIER_LOG("%s: AUTO-FIT ENGINE -> Insufficient free VRAM (%.2f MB free vs %.2f MB required per slot), expert tiering on GPU disabled\n",
                           __func__, (double)free_vram / (1024.0*1024.0), (double)bytes_per_slot_all_layers / (1024.0*1024.0));
        }
    }

    // clamp a forced S to what fits; the unclamped path OOMs at graph capture
    if (!g_variable_placement && manual_S && bytes_per_slot_all_layers > 0 && !warm_requested) {
        const int afford = (int) (usable_vram / bytes_per_slot_all_layers);
        if (g_S > afford) {
            TIER_LOG("%s: manual S = %d exceeds free VRAM, clamping to %d\n", __func__, g_S, afford);
            g_S = std::max(afford, 0);
        }
    }

    // With an explicitly requested warm tier, keep the existing/default fixed
    // tier first, reserve its sentinel, then consume only remaining slot-sized
    // VRAM. Auto remains conservatively capped at four slots by default, but
    // the cap is explicit so larger GPUs can use a measured higher limit.
    if (warm_requested && bytes_per_slot_all_layers > 0) {
        const int slot_budget = (int) (usable_vram / bytes_per_slot_all_layers);
        const int fixed_afford = std::max(slot_budget - 1, 0);
        g_S = std::min(g_S, n_expert);
        if (g_S > fixed_afford) {
            TIER_LOG("%s: fixed S = %d leaves no safe sentinel budget, clamping to %d\n", __func__, g_S, fixed_afford);
            g_S = fixed_afford;
        }
        const int warm_afford = std::max(slot_budget - g_S - 1, 0);
        const int requested = g_warm_auto ? std::min(warm_afford, std::min(g_warm_auto_max, n_expert)) : g_W;
        g_W = std::min(requested, warm_afford);
        if (!g_warm_auto && g_W < requested) {
            TIER_LOG("%s: warm W = %d exceeds remaining VRAM, clamping to %d\n", __func__, requested, g_W);
        }
        TIER_LOG("%s: HYBRID AUTO-FIT -> fixed S = %d, warm W = %d (slot budget %d, per-slot %.2f MiB)\n",
                __func__, g_S, g_W, slot_budget, (double) bytes_per_slot_all_layers/(1024.0*1024.0));
    }

    if (g_S <= 0) {
        TIER_LOG("%s: expert tiering disabled (S=0)\n", __func__);
        return;
    }
    ggml_backend_buffer_type_t buft_gpu = ggml_backend_dev_buffer_type(dev);

    // LLAMA_EXPERT_LEND_KV: the budget of S slots and a sentinel becomes chunks, KV chunks come on top
    kv_plan plan;
    bool kv_mode = false;
    if (g_kv.owner) {
        read_kv_lend_env();
        g_kv.limit     = std::max(g_kv_min_cells, g_kv.used);
        if (g_adapt || g_W > 0 || g_variable_placement || g_hot_set_mode || !lend_partial_requested() ||
                g_replan_max <= 0 || g_replan_decode_interval <= 0 || ggml_backend_buffer_get_type(g_kv.buf) != buft_gpu) {
            TIER_LOG("%s: LLAMA_EXPERT_LEND_KV needs the static fixed tier with LLAMA_EXPERT_LEND_PARTIAL and the decode replan; off\n", __func__);
        } else {
            plan.layers.resize(n_layer);
            for (int il = 0; il < n_layer; ++il) {
                const llama_layer & l = model.layers[il];
                if (il >= (int) heat.size() || heat[il].empty()) {
                    continue;
                }
                for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
                    if (w && ggml_backend_buffer_is_host(w->buffer) && tier_canon(w) == w && w->ne[3] == 1 && (int) w->ne[2] == n_expert) {
                        kv_plan_store st;
                        st.w     = w;
                        st.slice = ggml_nbytes(w)/n_expert;
                        plan.layers[il].stores.push_back(st);
                    }
                }
            }
            kv_mode = kv_plan_build(plan, buft_gpu, (size_t) (g_S + 1)*bytes_per_slot_all_layers, n_expert);
            if (!kv_mode) {
                TIER_LOG("%s: LLAMA_EXPERT_LEND_KV: cannot map the hot stores, using plain ones\n", __func__);
            }
        }
    }
    static ggml_context * ctx_window = nullptr; // owned for process lifetime
    ggml_backend_buffer_type_t buft_cpu = ggml_backend_cpu_buffer_type();

    struct ggml_init_params ip_gpu = {
        /*.mem_size   =*/ ggml_tensor_overhead()*2*n_tensors + 1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    struct ggml_init_params ip_cpu = {
        /*.mem_size   =*/ ggml_tensor_overhead()*2*n_tensors + 1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    g_ctx_gpu = ggml_init(ip_gpu);
    g_ctx_cpu = ggml_init(ip_cpu);
    if (kv_mode) {
        ctx_window = ggml_init(ip_gpu);
    }

    std::vector<int32_t> lut_host(n_expert);
    std::vector<int32_t> mask_host(n_expert);
    std::vector<char>    zeros;

    size_t total_bytes = 0;
    int64_t hits = 0, total = 0;

    for (int il = 0; il < n_layer; il++) {
        const llama_layer & l = model.layers[il];
        const int fixed_s = g_hot_set_mode ? (int) g_hot_set[model.hparams.loop_layer(il)].size() :
            g_variable_placement ? g_placement.layers[il].fixed_slots : kv_mode ? plan.layers[il].n_open : g_S;

        // top-S experts of this layer by heat
        std::vector<int32_t> top;
        if (g_hot_set_mode) {
            top = g_hot_set[model.hparams.loop_layer(il)];
        } else if (il < (int) heat.size() && !heat[il].empty()) {
            auto h = heat[il];
            std::sort(h.begin(), h.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            int64_t layer_total = 0;
            for (const auto & p : h) {
                layer_total += p.first;
            }
            for (int i = 0; i < (int) h.size() && i < fixed_s; i++) {
                top.push_back(h[i].second);
                hits += h[i].first;
            }
            total += layer_total;
        }
        if (top.empty()) {
            if (!g_adapt && g_W == 0) {
                continue;
            }
            for (int i = 0; i < std::min(fixed_s, n_expert); i++) {
                top.push_back(i);
            }
        }
        if ((g_adapt || g_W > 0) && (int) top.size() < fixed_s) {
            for (int expert = 0; expert < n_expert && (int) top.size() < fixed_s; ++expert) {
                if (std::find(top.begin(), top.end(), expert) == top.end()) {
                    top.push_back(expert);
                }
            }
        }

        const int sentinel = (g_adapt || g_W > 0) ? fixed_s + g_W : kv_mode ? plan.layers[il].sentinel : (int) top.size();
        std::fill(lut_host.begin(),  lut_host.end(),  (int32_t) sentinel);
        std::fill(mask_host.begin(), mask_host.end(), 1);
        for (int s = 0; s < (int) top.size(); s++) {
            lut_host[top[s]]  = s;
            mask_host[top[s]] = 0;
        }

        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            if (!w || !ggml_backend_buffer_is_host(w->buffer) || tier_canon(w) != w) {
                continue;
            }
            if (w->ne[3] != 1 || (int) w->ne[2] != n_expert) {
                continue;
            }
            const size_t slice = ggml_nbytes(w)/n_expert;

            store s;
            const int n_slots = sentinel + 1;
            s.w_hot  = ggml_new_tensor_3d(kv_mode ? ctx_window : g_ctx_gpu, w->type, w->ne[0], w->ne[1], n_slots);
            s.lut    = ggml_new_tensor_2d(g_ctx_gpu, GGML_TYPE_I32, 1, n_expert);
            s.mask   = ggml_new_tensor_1d(g_ctx_cpu, GGML_TYPE_I32, n_expert);
            s.counts = ggml_new_tensor_1d(g_ctx_cpu, GGML_TYPE_I32, n_expert + 1);
            s.il      = il;
            s.sentinel = sentinel;
            s.is_down = (w == l.ffn_down_exps);
            s.full    = !g_adapt && g_W == 0 && (int) top.size() == n_expert;

            ggml_set_name(s.w_hot, (std::string(w->name) + ".hot").c_str());
            if (kv_mode) {
                const size_t cs = g_chunked->chunk_size(buft_gpu);
                for (const auto & st : plan.layers[il].stores) {
                    if (st.w == w) {
                        ggml_backend_tensor_alloc(plan.window, s.w_hot, (char *) ggml_backend_buffer_get_base(plan.window) + st.base);
                        s.lend_bytes = st.own*cs;
                        s.own_bytes  = (st.own + st.kv.size())*cs;
                    }
                }
            }

            // tensors are allocated lazily below per-context; collect first
            // (allocation happens after all tensors are created)
            g_stores[w] = s;
            total_bytes += kv_mode ? s.own_bytes : ggml_nbytes(s.w_hot);
            (void) slice;
        }

        // per-layer tensors are ready; fill them after global allocation
    }

    // allocate all tensors
    ggml_backend_buffer_t buf_gpu = ggml_backend_alloc_ctx_tensors_from_buft(g_ctx_gpu, buft_gpu);
    g_buf_gpu = buf_gpu;
    ggml_backend_buffer_t buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(g_ctx_cpu, buft_cpu);
    if (!buf_gpu) {
        if (g_stores.empty()) {
            // static mode without heat data or hot set: no layer picked an expert
            TIER_LOG("%s: expert tiering has no hot experts (static mode without heat data), CPU host execution\n", __func__);
        } else {
            TIER_LOG("%s: expert tiering GPU allocation failed (VRAM full), falling back to CPU host execution\n", __func__);
        }
        return;
    }
    ggml_backend_buffer_set_usage(buf_gpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (kv_mode) {
        ggml_backend_buffer_set_usage(plan.window, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(plan.arena,  GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        g_kv_chunks.resize(plan.order.size());
        for (int il = 0; il < n_layer; ++il) {
            for (const auto & st : plan.layers[il].stores) {
                for (size_t i : st.kv) {
                    g_kv_chunks[i] = {plan.order[i], g_kv.first_cell[plan.order[i]], il, &g_stores.at(st.w)};
                    g_kv.lent[plan.order[i]] = 1;
                }
            }
        }
        g_kv_held = g_kv_chunks.size();
    }
    if (buf_cpu) {
        ggml_backend_buffer_set_usage(buf_cpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    // fill lut/mask/hot weights
    std::vector<llama_upload_job> uploads; // LLAMA_LOAD_THREADS
    g_layers.resize(n_layer);
    for (int il = 0; il < n_layer; il++) {
        const llama_layer & l = model.layers[il];
        const int fixed_s = g_hot_set_mode ? (int) g_hot_set[model.hparams.loop_layer(il)].size() :
            g_variable_placement ? g_placement.layers[il].fixed_slots : kv_mode ? plan.layers[il].n_open : g_S;

        std::vector<int32_t> top;
        if (g_hot_set_mode) {
            top = g_hot_set[model.hparams.loop_layer(il)];
        } else if (il < (int) heat.size() && !heat[il].empty()) {
            auto h = heat[il];
            std::sort(h.begin(), h.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            for (int i = 0; i < (int) h.size() && i < fixed_s; i++) {
                top.push_back(h[i].second);
            }
        }
        if (top.empty()) {
            if (!g_adapt && g_W == 0) {
                continue;
            }
            for (int i = 0; i < std::min(fixed_s, n_expert); i++) {
                top.push_back(i);
            }
        }
        if ((g_adapt || g_W > 0) && (int) top.size() < fixed_s) {
            for (int expert = 0; expert < n_expert && (int) top.size() < fixed_s; ++expert) {
                if (std::find(top.begin(), top.end(), expert) == top.end()) {
                    top.push_back(expert);
                }
            }
        }

        const int sentinel = (g_adapt || g_W > 0) ? fixed_s + g_W : kv_mode ? plan.layers[il].sentinel : (int) top.size();
        std::fill(lut_host.begin(),  lut_host.end(),  (int32_t) sentinel);
        std::fill(mask_host.begin(), mask_host.end(), 1);
        for (int s = 0; s < (int) top.size(); s++) {
            lut_host[top[s]]  = s;
            mask_host[top[s]] = 0;
        }

        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            auto it = g_stores.find(w);
            if (it == g_stores.end()) {
                continue;
            }
            store & s = it->second;
            const size_t slice = ggml_nbytes(w)/n_expert;
            s.sentinel = sentinel;

            ggml_backend_tensor_set(s.lut,  lut_host.data(),  0, n_expert*sizeof(int32_t));
            ggml_backend_tensor_set(s.mask, mask_host.data(), 0, n_expert*sizeof(int32_t));

            if (zeros.size() < slice) {
                zeros.assign(slice, 0);
            }
            if (s.w_hot && s.w_hot->buffer) {
                for (int slot = (int) top.size(); slot <= sentinel && !kv_mode; ++slot) {
                    ggml_backend_tensor_set(s.w_hot, zeros.data(), slice*slot, slice);
                }
                for (int sl = 0; sl < (int) top.size(); sl++) {
                    const void * src_ptr = w->data ? (const char *) w->data + slice*top[sl] : zeros.data();
#if defined(__linux__)
                    int fd = -1;
                    uint64_t file_offs = 0;
                    if (llama_upload_threads() > 0 && w->data && moe_file_resolver(src_ptr, &fd, &file_offs)) {
                        uploads.push_back({s.w_hot, slice*sl, src_ptr, fd, file_offs, slice});
                        continue;
                    }
#endif
                    ggml_backend_tensor_set(s.w_hot, src_ptr, slice*sl, slice);
                }
            }
        }

        // group the stores of this layer for stats/repin
        layer_tier L;
        L.il       = il;
        L.n_expert = n_expert;
        L.sentinel = sentinel;
        L.n_fixed  = kv_mode ? sentinel : fixed_s;
        L.n_open   = kv_mode ? fixed_s : -1;
        L.n_slots  = sentinel + 1;
        L.slot_expert.assign(L.n_slots, -1);
        L.dwell.assign(g_W > 0 ? fixed_s : L.n_slots, 0);
        L.lut_host = lut_host;
        L.score.assign(n_expert, 0.0f);
        L.cum.assign(n_expert, 0);
        L.observed.assign(n_expert, 0);
        if (il < (int) heat.size()) {
            for (const auto & p : heat[il]) {
                L.cum[p.second]   = (uint64_t) p.first;
                L.score[p.second] = (float) p.first; // warm start from seed
            }
        }
        for (int s = 0; s < (int) top.size(); s++) {
            L.slot_expert[s] = top[s];
        }
        if (g_W > 0) {
            L.warm_cache.reset(n_expert, fixed_s, g_W, top);
            L.warm_admission.reset(n_expert, (uint64_t) g_warm_admission_window);
            L.warm_frequency.assign(n_expert, 0.0f);
            L.warm_pending.assign(g_W, -1);
            L.warm_enabled = true;
            L.slot_expert = L.warm_cache.slot_experts();
            L.lut_host = L.warm_cache.lut();
        }
        for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
            auto it = g_stores.find(w);
            if (it == g_stores.end()) {
                continue;
            }
            memset(it->second.counts->data, 0, (n_expert + 1)*sizeof(int32_t));
            L.ws.push_back({w, &it->second});
            if (it->second.is_down) {
                L.sd = &it->second;
            }
        }
        if (!L.ws.empty()) {
            if (L.warm_enabled) {
                warm_invariant_abort(L, "init");
            } else if (g_adapt) {
                fixed_invariant_abort(L, "init");
            }
            g_layers[il] = std::move(L);
        }
    }
    if (!uploads.empty()) {
        llama_upload(uploads);
    }

    if (g_hot_set_mode) {
        const char * lend_env = getenv("LLAMA_EXPERT_LEND_FULL");
        if (!lend_env || atoi(lend_env) != 0) {
            build_lend_regions();
        }
    }
    if (lend_partial_requested()) {
        if (g_adapt) {
            TIER_LOG("%s: LLAMA_EXPERT_LEND_PARTIAL needs fixed hot slots (no adaptation)\n", __func__);
        } else {
            // the scheduler asks for slots of its largest host expert weight
            size_t slot_size = 0;
            for (const llama_layer & l : model.layers) {
                for (const ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
                    if (w && w->buffer && ggml_backend_buffer_is_host(w->buffer)) {
                        slot_size = std::max(slot_size, ggml_nbytes(w));
                    }
                }
            }
            if (lend_compute_requested()) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                g_buffer_alias = reg ? (buffer_alias_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buffer_alias") : nullptr;
                if (!g_buffer_alias) {
                    TIER_LOG("%s: LLAMA_EXPERT_LEND_COMPUTE needs a backend with buffer aliases (CUDA)\n", __func__);
                }
            }
            if (kv_mode) {
                // the stores' own chunks are adjacent in the arena
                const size_t cs = g_chunked->chunk_size(buft_gpu);
                const int run = g_lend_run_next++;
                size_t lent = 0;
                for (const auto & l : plan.layers) {
                    for (const auto & st : l.stores) {
                        if (st.own == 0) {
                            continue;
                        }
                        lend_region r;
                        r.buf  = plan.arena;
                        r.base = (char *) ggml_backend_buffer_get_base(plan.arena) + st.first*cs;
                        r.size = st.own*cs;
                        r.run  = run;
                        r.stores.push_back({&g_stores.at(st.w), st.w});
                        g_lend.push_back(r);
                        lent += r.size;
                    }
                }
                TIER_LOG("%s: %zu stores lend %.2f MiB to the prefill (slot %.2f MiB)\n",
                        __func__, g_lend.size(), lent/(1024.0*1024.0), slot_size/(1024.0*1024.0));
            } else {
                build_partial_lend_regions(slot_size, g_buffer_alias != nullptr);
            }
        }
    }
    if (lend_restore_staged_requested() && !g_lend.empty()) {
        // allocate the staging buffers now, not on the first request's critical path
        restore_stager_ready(g_lend[0].buf);
    }

    if (g_prefetch_requested) {
        if (g_W <= 0) {
            TIER_LOG("%s: async prefetch disabled because no warm slots fit\n", __func__);
            g_prefetch_requested = false;
        } else if (!init_async_resources(dev, max_layer_staging_bytes)) {
            TIER_LOG("%s: async prefetch initialization failed; using the synchronous warm-cache path\n", __func__);
            g_prefetch_requested = false;
        }
    }

    if ((g_replan_max > 0 || g_replan_trace) && (g_adapt || g_W > 0 || g_variable_placement)) {
        TIER_LOG("expert_tier: LLAMA_EXPERT_PROMPT_REPLAN needs the static fixed tier (no adaptation, warm slots or placement manifest); off\n");
        g_replan_max = 0;
        g_replan_trace = false;
    }
    if (g_replan_max > 0 && g_replan_decode_interval > 0) {
        TIER_LOG("expert_tier: decode replan: up to %d swaps/layer after %d then every %d tokens, graphs <= %d, margins %.5f/%.5f, payback %.2f, keep %.2f, seed weight %.2f, pages %d\n",
                g_replan_max, g_replan_min_tokens, g_replan_decode_interval, g_tmax, g_replan_first_margin, g_replan_margin, g_replan_payback, g_replan_keep, g_replan_seed_weight, g_replan_pages);
    } else if (g_replan_max > 0) {
        TIER_LOG("expert_tier: prompt replan: up to %d swaps/layer after prompts of >= %d tokens (graphs of >= %d tokens count), seed weight %.2f, pages %d\n",
                g_replan_max, g_replan_min_tokens, g_replan_ubatch, g_replan_seed_weight, g_replan_pages);
    }
    if (g_replan_trace) {
        TIER_LOG("expert_tier: replan trace: decode coverage per request\n");
    }
    g_collect_counts = g_adapt || g_W > 0 || stats_enabled || usage_enabled || json_stats_enabled || g_timing_enabled;
    if (g_static_no_sync_requested) {
        std::vector<const char *> blockers;
        if (g_adapt) {
            blockers.push_back("LLAMA_EXPERT_ADAPT is enabled");
        }
        if (g_W > 0 || warm_config_requested) {
            blockers.push_back("warm slots are enabled or requested");
        }
        if (stats_enabled || usage_enabled || json_stats_enabled || g_timing_enabled) {
            blockers.push_back("expert stats or usage output is enabled");
        }
        if (llama_expert_lookahead::enabled()) {
            blockers.push_back("lookahead trace is enabled");
        }
        if (blockers.empty()) {
            g_static_no_sync_active = true;
            g_collect_counts = false;
            TIER_LOG("expert_tier: static no-sync enabled; per-graph tier updates are disabled\n");
        } else {
            TIER_LOG("expert_tier: static no-sync rejected:");
            for (const char * blocker : blockers) {
                TIER_LOG(" %s;", blocker);
            }
            TIER_LOG(" using synchronized tier updates\n");
        }
    }

    if (g_variable_placement) {
        TIER_LOG("%s: expert tiering on: variable fixed slots (max %d) + %d warm slots/layer, %zu tensors, %.2f GiB pinned, seed coverage %.1f%%\n",
                __func__, g_S, g_W, g_stores.size(), (double) total_bytes/(1 << 30),
                total > 0 ? 100.0*hits/total : 0.0);
    } else {
        TIER_LOG("%s: expert tiering on: %d fixed + %d warm slots/layer, %zu tensors, %.2f GiB pinned, seed coverage %.1f%%\n",
                __func__, g_S, g_W, g_stores.size(), (double) total_bytes/(1 << 30),
                total > 0 ? 100.0*hits/total : 0.0);
    }
    if (const char * lock = getenv("LLAMA_EXPERT_RAM_LOCK_GIB")) {
        const double gib = atof(lock);
        if (gib > 0.0 && !g_adapt && g_W == 0) {
            lock_cold_experts(gib);
        } else if (gib > 0.0) {
            TIER_LOG("%s: LLAMA_EXPERT_RAM_LOCK_GIB needs a static tier (no adaptation, no warm slots)\n", __func__);
        }
    }
#if defined(__linux__)
    // Prefetch the cold experts through the model file instead of the
    // mapping: posix_fadvise reaches the device faster than madvise for the
    // scattered expert pattern (measured 3.1 GB/s against 1.9 GB/s).
    if (const char * fadvise_env = getenv("LLAMA_EXPERT_FADVISE")) {
        if (!strcmp(fadvise_env, "1")) {
            g_use_fadvise = true;
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_reg_t reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
            using set_resolver_fn = void (*)(ggml_moe_file_resolver_fn);
            set_resolver_fn set_resolver = reg
                ? (set_resolver_fn) ggml_backend_reg_get_proc_address(reg, "ggml_set_moe_file_resolver")
                : nullptr;
            if (set_resolver) {
                set_resolver(moe_file_resolver);
                TIER_LOG("%s: cold expert prefetch uses posix_fadvise on the model file\n", __func__);
            } else {
                TIER_LOG("%s: posix_fadvise prefetch unavailable, using madvise\n", __func__);
            }
        }
    }
#endif
    if (llama_expert_pages::requested()) {
        std::vector<llama_expert_pages::layer> pages;
        for (const auto & L : g_layers) {
            if (L.ws.empty()) {
                continue;
            }
            llama_expert_pages::layer p;
            for (const auto & ws : L.ws) {
                p.weights.push_back(ws.first);
            }
            p.heat = L.score;
            for (const int32_t slot : L.lut_host) {
                p.on_device.push_back(slot != L.sentinel);
            }
            const ggml_tensor * bias = model.layers[L.il].ffn_exp_probs_b;
            if (bias && bias->type == GGML_TYPE_F32 && ggml_nelements(bias) == L.n_expert) {
                p.bias.resize(L.n_expert);
                ggml_backend_tensor_get(bias, p.bias.data(), 0, ggml_nbytes(bias));
            }
            pages.push_back(std::move(p));
        }
        llama_expert_pages::init(model, std::move(pages));
    }
    if (usage_enabled) {
        TIER_LOG("%s: expert usage export mode: %s\n", __func__,
                g_usage_mode == expert_usage_mode::session ? "session" : "cumulative");
        TIER_LOG("%s: expert usage checkpoint: %s (%s)\n", __func__, g_usage_path.c_str(),
                g_usage_checkpoint_request ? "after each request and at exit" : "at exit");
    }
    if (g_adapt) {
        TIER_LOG("%s: fixed-tier adaptation publication: %s%s\n", __func__,
                g_adapt_interval == adapt_interval::request ? "request boundary" : "every completed graph",
                g_mtp_n > 0 ? " (MTP-safe)" : "");
        TIER_LOG("%s: CUDA graph caching during adaptation: %s\n", __func__,
                g_mutable_disabled_cuda_graphs ? "disabled" : "enabled (experimental)");
    }
    TIER_LOG("%s: CPU cold singleton chunk size: %d rows; block-parallel activation: %s; expert pipeline: %s; down prefetch: %d; row reuse: %s; multi-row AVX2: %s; fused Gate/Up AVX2: %s; shared hot IDs: %s; skip-sentinel MMVQ: %s; async overlap: %s\n",
            __func__, g_cpu_single_row_chunk, g_cpu_parallel_activation ? "on" : "off", g_cpu_expert_pipeline ? "on" : "off",
            g_cpu_down_prefetch, g_cpu_reuse_rows ? "on" : "off", g_cpu_multi_row ? "on" : "off",
            g_cpu_fused_gate_up ? "on" : "off", g_shared_hot_ids ? "on" : "off",
            g_skip_sentinel ? "on" : "off", g_cpu_async ? "on" : "off");
    if (g_W > 0) {
        if (g_warm_admission == warm_admission_mode::frequency) {
            TIER_LOG("%s: warm admission frequency window=%d graphs replace_ratio=%.2f\n",
                    __func__, g_warm_admission_window, g_warm_replace_ratio);
        } else if (g_warm_admission == warm_admission_mode::second_hit) {
            TIER_LOG("%s: warm admission second-hit window=%d graphs\n", __func__, g_warm_admission_window);
        } else {
            TIER_LOG("%s: warm admission immediate\n", __func__);
        }
        if (g_q_star < 1.0f) {
            TIER_LOG("%s: warm admit budget q*=%.3f (copies per layer <= round(q* * cold misses), cap W)\n",
                    __func__, g_q_star);
        }
    }

    const char * bridge_consume_env = getenv("GGML_CUDA_EXPERT_BRIDGE_CONSUME");
    const bool bridge_consume = bridge_consume_env && !strcmp(bridge_consume_env, "1");
    const char * bridge_layers_env = getenv("GGML_CUDA_EXPERT_BRIDGE_LAYERS");
    if (!bridge_layers_env || !bridge_layers_env[0]) bridge_layers_env = getenv("GGML_CUDA_EXPERT_BRIDGE_LAYER");
    if (bridge_layers_env && !g_adapt && g_W == 0 &&
            (!bridge_consume || (!g_cpu_async && !g_static_no_sync_active))) {
        std::vector<int> bridge_layers;
        if (parse_bridge_layers(bridge_layers_env, bridge_layers)) {
            using register_fn = bool (*)(
                    int, const void *, size_t, const void *, size_t,
                    int, int, int, int, const uint8_t *);
            using claim_fn = bool (*)(int, int, int, int64_t);
            using fetch_fn = bool (*)(int, int, int, float *, float *, int64_t);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            register_fn register_bridge = (register_fn) ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_cuda_expert_bridge_register");
            int registered_layers = 0;
            for (int bridge_layer : bridge_layers) {
                if (!register_bridge || bridge_layer >= n_layer || bridge_layer >= (int) g_layers.size()) {
                    TIER_LOG("%s: CUDA expert bridge rejected invalid layer %d\n", __func__, bridge_layer);
                    continue;
                }
                const llama_layer & layer = model.layers[bridge_layer];
                const layer_tier & tier = g_layers[(size_t) bridge_layer];
                ggml_tensor * gate = layer.ffn_gate_exps;
                ggml_tensor * up = layer.ffn_up_exps;
                if (gate && up && gate->data && up->data && tier.n_expert == n_expert &&
                        gate->ne[3] == 1 && up->ne[3] == 1 &&
                        gate->ne[2] == n_expert && up->ne[2] == n_expert) {
                    std::vector<uint8_t> cold((size_t) n_expert, 1);
                    for (int expert = 0; expert < n_expert; ++expert) {
                        cold[(size_t) expert] = tier.lut_host[(size_t) expert] == tier.sentinel ? 1 : 0;
                    }
                    const size_t gate_slice = ggml_nbytes(gate)/(size_t) n_expert;
                    const size_t up_slice = ggml_nbytes(up)/(size_t) n_expert;
                    if (!register_bridge(bridge_layer, gate->data, gate_slice,
                                up->data, up_slice, n_expert, gate->type,
                                (int) gate->ne[0], (int) gate->ne[1], cold.data())) {
                        TIER_LOG("%s: CUDA expert bridge registration rejected for layer %d\n", __func__, bridge_layer);
                    } else {
                        registered_layers++;
                    }
                }
            }
            if (registered_layers > 0 && bridge_consume) {
                claim_fn claim = (claim_fn) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_expert_bridge_claim_gate_up");
                fetch_fn fetch = (fetch_fn) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_expert_bridge_fetch_gate_up");
                if (claim && fetch) {
                    ggml_cpu_moe_set_transient_gate_up(claim, fetch);
                    const char * verify = getenv("GGML_CUDA_EXPERT_BRIDGE_VERIFY");
                    ggml_cpu_moe_set_transient_gate_up_verify(verify && !strcmp(verify, "1"));
                }
            }
            if (registered_layers > 0 && g_mtp_n > 0) {
                TIER_LOG("%s: CUDA expert bridge enabled for %d layers in MTP-%d target verification graphs\n",
                        __func__, registered_layers, g_mtp_n);
            }
        }
    } else if (bridge_layers_env) {
        TIER_LOG("%s: CUDA expert bridge disabled by adaptation, warm slots, or an incompatible consume mode\n", __func__);
    }
}

// LLAMA_EXPERT_RAM_LOCK_GIB: a model larger than RAM reads its cold experts
// through the page cache, and a prefill or another process evicts the hot ones
// among them. mlock keeps the cold experts with the highest seed scores in RAM.
// Locking reads them from the SSD, so it runs in a background thread.
static void lock_cold_experts(double gib) {
#if defined(__linux__)
    struct candidate { float score; int il; int expert; };
    std::vector<candidate> cands;
    for (const auto & L : g_layers) {
        if (L.ws.empty()) {
            continue;
        }
        for (int e = 0; e < L.n_expert; ++e) {
            if (L.lut_host[(size_t) e] == L.sentinel && L.score[(size_t) e] > 0.0f) {
                cands.push_back({L.score[(size_t) e], L.il, e});
            }
        }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const candidate & a, const candidate & b) {
        return a.score > b.score;
    });
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t budget = (size_t) (gib * (double) (1ull << 30));
    std::vector<std::pair<uintptr_t, size_t>> ranges;
    size_t total = 0;
    for (const auto & c : cands) {
        size_t bytes = 0;
        for (const auto & ws : g_layers[(size_t) c.il].ws) {
            bytes += ws.first->nb[2];
        }
        if (total + bytes > budget) {
            break;
        }
        for (const auto & ws : g_layers[(size_t) c.il].ws) {
            const uintptr_t addr = (uintptr_t) ws.first->data + (size_t) c.expert*ws.first->nb[2];
            const uintptr_t start = addr & ~(uintptr_t) (page - 1);
            const uintptr_t end = (addr + ws.first->nb[2] + page - 1) & ~(uintptr_t) (page - 1);
            ranges.push_back({start, (size_t) (end - start)});
        }
        total += bytes;
    }
    const size_t n_slabs = ranges.size();
    TIER_LOG("%s: locking %.2f GiB of cold experts in RAM in the background\n", __func__,
            (double) total/(1ull << 30));
    std::thread([ranges = std::move(ranges), total, n_slabs]() {
        const auto t0 = std::chrono::steady_clock::now();
        size_t locked = 0;
        for (const auto & r : ranges) {
            if (mlock((void *) r.first, r.second) != 0) {
                TIER_LOG("lock_cold_experts: mlock failed after %.2f GiB: %s (raise the memlock limit)\n",
                        (double) locked/(1ull << 30), strerror(errno));
                return;
            }
            locked += r.second;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        TIER_LOG("lock_cold_experts: %.2f GiB (%zu slabs) locked in %.1f s\n",
                (double) locked/(1ull << 30), n_slabs, s);
        (void) total;
    }).detach();
#else
    (void) gib;
#endif
}

void init_kv_layers(const llama_model & model) {
    if (!kv_layers_requested() || !g_kv.owner || !g_hot_set_mode || g_layers.empty() || !g_kv_layers.empty()) {
        return;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(g_kv.buf);
    if (!g_buf_gpu || ggml_backend_buffer_get_type(g_buf_gpu) != buft) {
        return;
    }
    read_kv_lend_env();
    const size_t cs    = g_chunked->chunk_size(buft);
    const size_t align = ggml_backend_buft_get_alignment(buft);

    std::vector<size_t> order; // free chunks, highest cells first
    for (size_t c = 0; c < g_kv.first_cell.size(); ++c) {
        if (g_kv.first_cell[c] != UINT32_MAX && g_kv.first_cell[c] >= g_kv_min_cells) {
            order.push_back(c);
        }
    }
    std::stable_sort(order.begin(), order.end(), [](size_t a, size_t b) { return g_kv.first_cell[a] > g_kv.first_cell[b]; });

    struct item { ggml_tensor * w; size_t off; };
    std::vector<std::vector<item>>      items;
    std::vector<ggml_backend_chunk_ref> refs;
    size_t next = 0;
    std::istringstream list(getenv("LLAMA_EXPERT_LEND_KV_LAYERS"));
    std::string field;
    while (std::getline(list, field, ',')) {
        int phys = -1;
        if (!parse_nonnegative_int(field.c_str(), phys)) {
            TIER_LOG("%s: invalid layer '%s' in LLAMA_EXPERT_LEND_KV_LAYERS\n", __func__, field.c_str());
            break;
        }
        std::vector<item> it;
        size_t size = 0;
        for (int il = 0; il < (int) model.layers.size(); ++il) {
            const llama_layer & l = model.layers[il];
            for (ggml_tensor * w : {l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps}) {
                if ((int) model.hparams.loop_layer(il) == phys && w && ggml_backend_buffer_is_host(w->buffer) &&
                        tier_canon(w) == w && w->ne[3] == 1 && g_stores.find(w) == g_stores.end()) {
                    size = GGML_PAD(size, align);
                    it.push_back({w, refs.size()*cs + size});
                    size += ggml_backend_buft_get_alloc_size(buft, w);
                }
            }
        }
        const size_t n = (size + cs - 1)/cs;
        if (it.empty()) {
            TIER_LOG("%s: layer %d has no expert weights on the host or is pinned already\n", __func__, phys);
            continue;
        }
        if (next + n > order.size()) {
            TIER_LOG("%s: layer %d needs %.0f MiB, %.0f MiB of the KV cache are left\n", __func__, phys,
                    n*cs/1048576.0, (order.size() - next)*cs/1048576.0);
            break;
        }
        kv_layer kl;
        kl.il = phys;
        for (size_t i = 0; i < n; ++i) {
            kl.chunks.push_back(order[next + i]);
            refs.push_back({g_kv.buf, order[next + i]});
        }
        next += n;
        kl.first_cell = g_kv.first_cell[kl.chunks.back()];
        g_kv_layers.push_back(std::move(kl));
        items.push_back(std::move(it));
    }
    if (g_kv_layers.empty()) {
        return;
    }
    ggml_backend_buffer_t window = g_chunked->alias(buft, refs.data(), refs.size());
    if (!window) {
        TIER_LOG("%s: cannot map the layers into the KV memory\n", __func__);
        g_kv_layers.clear();
        return;
    }
    ggml_backend_buffer_set_usage(window, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // both live as long as the process, like the other stores
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*4*g_kv_layers.size(), nullptr, true });
    for (size_t i = 0; i < g_kv_layers.size(); ++i) {
        for (const item & it : items[i]) {
            store s;
            s.w_hot = ggml_new_tensor_3d(ctx, it.w->type, it.w->ne[0], it.w->ne[1], it.w->ne[2]);
            s.il    = g_kv_layers[i].il;
            s.full  = true;
            s.away  = true;
            ggml_set_name(s.w_hot, (std::string(it.w->name) + ".hot").c_str());
            ggml_backend_tensor_alloc(window, s.w_hot, (char *) ggml_backend_buffer_get_base(window) + it.off);
            g_kv_layers[i].stores.push_back({&(g_stores[it.w] = s), it.w});
        }
    }
    kv_layers_fill();
}

static ggml_tensor * map_hot_ids(ggml_context * ctx, const store & s, ggml_tensor * ids) {
    ggml_tensor * ids_src = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids);
    ggml_tensor * ids_flat = ggml_reshape_1d(ctx, ids_src, ids->ne[0]*ids->ne[1]);
    ggml_tensor * hot_flat = ggml_get_rows(ctx, s.lut, ids_flat);
    return ggml_reshape_2d(ctx, hot_flat, ids->ne[0], ids->ne[1]);
}

static void mark_skip_sentinel(ggml_tensor * hot, const store & s) {
    if (!g_skip_sentinel || !hot) {
        return;
    }
    // op_params[0]=1 enables CUDA MMVQ skip; op_params[1]=sentinel slot index.
    // The sentinel weight channel is zeroed at tier init, so the math result is
    // exact zero whether the kernel loads the zeros or takes the early exit.
    hot->op_params[0] = 1;
    hot->op_params[1] = s.sentinel;
}

ggml_tensor * build_hot_ids(ggml_context * ctx, ggml_tensor * w, ggml_tensor * ids) {
    if (!g_shared_hot_ids) {
        return nullptr;
    }
    auto it = g_stores.find(tier_canon(w));
    if (it == g_stores.end() || it->second.away || !it->second.lut || ids->ne[1] > (int64_t) g_tmax) {
        return nullptr;
    }
    note_store_read(it->second);

    return map_hot_ids(ctx, it->second, ids);
}

ggml_tensor * build_mul_mat_id(
        ggml_context * ctx,
        ggml_tensor * w,
        ggml_tensor * x,
        ggml_tensor * ids,
        ggml_tensor * hot_ids) {
    auto it = g_stores.find(tier_canon(w));
    if (it == g_stores.end() || it->second.away || ids->ne[1] > (int64_t) g_tmax) {
        return ggml_mul_mat_id(ctx, w, x, ids);
    }

    const store & s = it->second;
    note_store_read(s);
    if (!s.lut) {
        // LLAMA_EXPERT_LEND_KV_LAYERS: the slots are the experts
        return ggml_mul_mat_id(ctx, s.w_hot, x, ids);
    }

    if (!hot_ids) {
        hot_ids = map_hot_ids(ctx, s, ids);
    }
    GGML_ASSERT(hot_ids->ne[0] == ids->ne[0] && hot_ids->ne[1] == ids->ne[1]);
    ggml_tensor * hot = ggml_mul_mat_id(ctx, s.w_hot, x, hot_ids); // GPU
    mark_skip_sentinel(hot, s);

    if (g_hot_only || s.full) {
        return hot;
    }

    ggml_tensor * cold     = ggml_mul_mat_id_cold(ctx, w, x, ids, s.mask, nullptr); // CPU

    return ggml_add(ctx, hot, cold);
}

bool begin_moe_cold(bool eligible,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * ids) {
    g_hot_only = false;
    if (!eligible || g_stores.empty()) {
        return false;
    }
    auto ig = g_stores.find(tier_canon(gate_w));
    auto iu = g_stores.find(tier_canon(up_w));
    auto id = g_stores.find(tier_canon(down_w));
    if (ig == g_stores.end() || iu == g_stores.end() || id == g_stores.end() ||
        ids->ne[1] > (int64_t) g_tmax || id->second.full) {
        return false;
    }
    id->second.counts_wide = false;
    g_hot_only = true;
    return true;
}

bool cpu_async_enabled() {
    return g_cpu_async;
}

bool cold_first_enabled() {
    return g_cpu_async || g_cold_first;
}

ggml_tensor * end_moe_cold(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * x, ggml_tensor * ids,
        int act, float beta, float linear_beta, ggml_tensor * gate_up_scale, float swiglu_limit) {
    if (!g_hot_only) {
        return nullptr;
    }
    store & sd = g_stores.at(tier_canon(down_w));
    ggml_tensor * result = ggml_moe_cold(ctx, gate_w, up_w, down_w, x, ids, sd.mask,
            counting_build() ? sd.counts : nullptr, nullptr, nullptr, nullptr);
    result->op_params[0] = sd.il;
    if (act != 0 || gate_up_scale) {
        ggml_moe_cold_set_act(result, (enum ggml_moe_cold_act) act, beta, linear_beta, gate_up_scale);
    }
    if (swiglu_limit > 0.0f) {
        ggml_moe_cold_set_swiglu_limit(result, swiglu_limit);
    }
    return result;
}

#if defined(__linux__)
static const uintptr_t readahead_chunk = 128 * 1024;

static bool slab_resident(uintptr_t start, uintptr_t end, size_t page) {
    unsigned char vec[2048];
    const size_t n_pages = (end - start) / page;
    if (n_pages > sizeof(vec) || mincore((void *) start, end - start, vec) != 0) {
        return false;
    }
    for (size_t i = 0; i < n_pages; ++i) {
        if (!(vec[i] & 1)) {
            return false;
        }
    }
    return true;
}

// Resolve a file-backed host address to an open file descriptor and the byte
// offset inside that file. The cold expert path uses it to prefetch expert
// slabs with posix_fadvise instead of madvise: for the scattered expert
// access pattern of Ling that reaches the device with about 3.1 GB/s
// instead of 1.9 GB/s and needs no private copy of the weights.
struct file_mapping {
    uintptr_t start  = 0;
    uintptr_t end    = 0;
    uint64_t  offset = 0;
    std::string path;
};

static std::vector<file_mapping> g_file_mappings;
static std::unordered_map<std::string, int> g_file_fds;
static std::mutex g_file_mappings_mutex;

static void load_file_mappings() {
    g_file_mappings.clear();
    std::ifstream maps("/proc/self/maps");
    if (!maps) {
        return;
    }
    std::string line;
    while (std::getline(maps, line)) {
        std::istringstream is(line);
        std::string range, perms, offset_str, dev, inode, path;
        if (!(is >> range >> perms >> offset_str >> dev >> inode)) {
            continue;
        }
        std::getline(is, path);
        const size_t first = path.find_first_not_of(" \t");
        if (first == std::string::npos) {
            continue;
        }
        path = path.substr(first);
        const size_t dash = range.find('-');
        if (dash == std::string::npos) {
            continue;
        }
        file_mapping m;
        m.start  = (uintptr_t) strtoull(range.substr(0, dash).c_str(), nullptr, 16);
        m.end    = (uintptr_t) strtoull(range.substr(dash + 1).c_str(), nullptr, 16);
        m.offset = (uint64_t) strtoull(offset_str.c_str(), nullptr, 16);
        // /proc/self/maps escapes a space in the path as \040
        std::string unescaped;
        for (size_t i = 0; i < path.size(); i++) {
            if (path[i] == '\\' && i + 3 < path.size() &&
                    path[i + 1] == '0' && path[i + 2] == '4' && path[i + 3] == '0') {
                unescaped += ' ';
                i += 3;
            } else {
                unescaped += path[i];
            }
        }
        m.path = unescaped;
        g_file_mappings.push_back(m);
    }
}

static bool moe_file_resolver(const void * addr, int * fd, uint64_t * offset) {
    const uintptr_t a = (uintptr_t) addr;
    g_resolver_calls++;
    std::lock_guard<std::mutex> lock(g_file_mappings_mutex);
    if (g_file_mappings.empty()) {
        load_file_mappings();
    }
    for (int attempt = 0; attempt < 2; attempt++) {
        for (const file_mapping & m : g_file_mappings) {
            if (a < m.start || a >= m.end) {
                continue;
            }
            auto it = g_file_fds.find(m.path);
            if (it == g_file_fds.end()) {
                const int f = open(m.path.c_str(), O_RDONLY);
                if (f < 0) {
                    return false;
                }
                it = g_file_fds.emplace(m.path, f).first;
            }
            *fd = it->second;
            *offset = m.offset + (a - m.start);
            g_resolver_hits++;
            return true;
        }
        // the address was not in the table: the mappings may have changed
        load_file_mappings();
    }
    return false;
}

// Prefetch a slab of expert weights. With a file descriptor the hint goes
// through posix_fadvise: it reaches the device faster than madvise for the
// scattered expert pattern and needs no private copy of the weights.
static void prefetch_slab(const void * base, uintptr_t start, uintptr_t end) {
    int fd = -1;
    uint64_t file_offset = 0;
    if (g_use_fadvise && moe_file_resolver(base, &fd, &file_offset)) {
        for (uintptr_t c = start; c < end; c += readahead_chunk) {
            const uint64_t len = std::min<uintptr_t>(readahead_chunk, end - c);
            posix_fadvise(fd, file_offset + (c - (uintptr_t) base), len, POSIX_FADV_WILLNEED);
        }
        return;
    }
    // the kernel reads at most one readahead window per WILLNEED call
    for (uintptr_t c = start; c < end; c += readahead_chunk) {
        madvise((void *) c, std::min<uintptr_t>(readahead_chunk, end - c), MADV_WILLNEED);
    }
}
#endif

// src: predicted ids, gate, up, down, cold mask. One work item per
// (predicted expert, weight matrix); hot experts are skipped.
static void page_prefetch_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(userdata);
#if defined(__linux__)
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const ggml_tensor * ids = dst->src[0];
    const int32_t * cold = (const int32_t *) dst->src[4]->data;
    const int64_t n_items = ids->ne[0] * ids->ne[1] * 3;
    for (int64_t i = ith; i < n_items; i += nth) {
        const int64_t k = (i / 3) % ids->ne[0];
        const int64_t t = (i / 3) / ids->ne[0];
        const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + k*ids->nb[0]);
        const ggml_tensor * w = dst->src[1 + i % 3];
        if (e < 0 || e >= w->ne[2] || !cold[e]) {
            continue;
        }
        const uintptr_t addr  = (uintptr_t) w->data + (size_t) e * w->nb[2];
        const uintptr_t start = addr & ~(page - 1);
        const uintptr_t end   = (addr + w->nb[2] + page - 1) & ~(page - 1);
        if (!slab_resident(start, end, page)) {
            prefetch_slab(w->data, start, end);
        }
    }
#else
    GGML_UNUSED(dst);
    GGML_UNUSED(ith);
    GGML_UNUSED(nth);
#endif
}

// src: router logits of the prediction, gate, cold mask. The I/O threads of the expert page cache do the reads.
static void page_prefetch_logits_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    if (ith == 0) {
        const ggml_tensor * logits = dst->src[0];
        for (int64_t t = 0; t < logits->ne[1]; t++) {
            llama_expert_pages::prefetch(dst->src[1]->data, (const float *) ((const char *) logits->data + t*logits->nb[1]),
                    (const int32_t *) dst->src[2]->data, g_page_prefetch_top_m);
        }
    }
}

bool page_prefetch_wants_logits() {
    return llama_expert_pages::active();
}

static int64_t page_prefetch_max_tokens() {
    return g_page_prefetch_max_tokens < 0 ? (int64_t) g_tmax : std::min<int64_t>(g_page_prefetch_max_tokens, g_tmax);
}

int page_prefetch_top_m(int64_t n_tokens) {
    return g_stores.empty() || n_tokens > page_prefetch_max_tokens() ? 0 : g_page_prefetch_top_m;
}

ggml_tensor * build_page_prefetch(ggml_context * ctx,
        ggml_tensor * gate_w, ggml_tensor * up_w, ggml_tensor * down_w,
        ggml_tensor * predicted_ids) {
    if (g_page_prefetch_top_m <= 0 || !predicted_ids || predicted_ids->ne[1] > page_prefetch_max_tokens()) {
        return nullptr;
    }
    auto ig = g_stores.find(tier_canon(gate_w));
    if (ig == g_stores.end() || g_stores.find(tier_canon(up_w)) == g_stores.end() ||
            g_stores.find(tier_canon(down_w)) == g_stores.end()) {
        return nullptr;
    }
    if (predicted_ids->type == GGML_TYPE_F32) {
        ggml_tensor * args[] = { predicted_ids, gate_w, ig->second.mask };
        ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, page_prefetch_logits_op, 1, nullptr);
        ggml_set_name(op, "expert_page_prefetch");
        return op;
    }
    ggml_tensor * args[] = { predicted_ids, gate_w, up_w, down_w, ig->second.mask };
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 5, page_prefetch_op, GGML_N_TASKS_MAX, nullptr);
    ggml_set_name(op, "expert_page_prefetch");
    return op;
}

ggml_tensor * build_moe_count(ggml_context * ctx, ggml_tensor * down_w, ggml_tensor * ids) {
    // prompt-sized batches skip the fused path; harvest router decisions anyway
    if (!counting_build() || g_hot_only || g_stores.empty()) {
        return nullptr;
    }
    auto it = g_stores.find(tier_canon(down_w));
    if (it == g_stores.end() || ids->ne[1] <= (int64_t) g_tmax) {
        return nullptr;
    }
    it->second.counts_wide = true;
    return ggml_moe_count(ctx, ids, it->second.counts);
}

}
