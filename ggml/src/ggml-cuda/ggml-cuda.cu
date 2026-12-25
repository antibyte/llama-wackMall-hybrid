#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/bad-memory.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/exl3.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/graph-fusion.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/mhc.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/round-nvfp4.cuh"
#include "ggml-cuda/attn-res.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/turbo4-wht.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/expert-bridge.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

struct ggml_cuda_expert_bridge_state {
    static constexpr size_t max_tokens = 32;
    static constexpr size_t id_capacity = 4096;
    static constexpr int max_candidates = 3;
    bool loaded = false;
    bool enabled = false;
    int layer = -1;
    char predictor_name[64] = {};
    char router_name[64] = {};
    std::string json_path;
    int32_t * predictor_ids = nullptr;
    int32_t * router_ids = nullptr;
    size_t predictor_capacity = id_capacity;
    size_t router_capacity = id_capacity;
    size_t predictor_count = 0;
    size_t router_count = 0;
    size_t predictor_width = 0;
    size_t predictor_tokens = 0;
    size_t router_width = 0;
    size_t router_tokens = 0;
    size_t input_tokens = 0;
    std::mutex mutex;
    uint64_t predictor_callbacks = 0;
    uint64_t router_callbacks = 0;
    uint64_t paired_callbacks = 0;
    uint64_t predictor_token_rows = 0;
    uint64_t router_token_rows = 0;
    uint64_t input_token_rows = 0;
    uint64_t bytes = 0;
    int64_t last_predictor_us = 0;
    int64_t lead_us = 0;
    bool registered = false;
    bool consume = false;
    bool verify = false;
    bool recurrence = false;
    bool telemetry = false;
    bool device_quant = false;
    bool hit_only = false;
    int cache_slots = 0;
    std::vector<int> cache_experts;
    std::vector<uint64_t> cache_ages;
    uint64_t cache_clock = 0;
    int candidate_limit = 1;
    int device = 0;
    const char * gate_data = nullptr;
    const char * up_data = nullptr;
    size_t gate_slice = 0;
    size_t up_slice = 0;
    int n_expert = 0;
    std::vector<uint8_t> cold_mask;
    char * staging = nullptr;
    void * device_scratch = nullptr;
    cudaStream_t copy_stream = nullptr;
    int n_embd = 0;
    int n_ff = 0;
    float * input_host = nullptr;
    block_q8_K * input_q8_host = nullptr;
    block_q8_K * input_q8_device = nullptr;
    float * output_host = nullptr;
    float * output_device = nullptr;
    cudaEvent_t input_d2h_start_event = nullptr;
    cudaEvent_t input_d2h_end_event = nullptr;
    cudaEvent_t compute_start_event = nullptr;
    cudaEvent_t input_h2d_end_event = nullptr;
    cudaEvent_t kernel_end_event = nullptr;
    cudaEvent_t output_d2h_end_event = nullptr;
    bool input_timing_pending = false;
    bool input_timing_device_quant = false;
    bool input_ready = false;
    bool result_ready = false;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool job_active = false;
    bool copy_requested = false;
    bool copy_done = false;
    bool router_known = false;
    int candidate_count = 0;
    int predicted_experts[max_candidates] = { -1, -1, -1 };
    bool actual_hits[max_candidates] = {};
    int queued_experts[max_candidates] = { -1, -1, -1 };
    int queued_count = 0;
    int actual_hit_count = 0;
    int pending_fetches = 0;
    int predicted_token = -1;
    int64_t job_start_us = 0;
    int64_t router_us = 0;
    int64_t copy_done_us = 0;
    uint64_t copies = 0;
    uint64_t copy_batches = 0;
    uint64_t useful_copies = 0;
    uint64_t late_copies = 0;
    uint64_t skipped_predictions = 0;
    uint64_t copied_bytes = 0;
    int64_t staging_us = 0;
    int64_t transfer_us = 0;
    int64_t exposed_wait_us = 0;
    uint64_t consumed_gate_up = 0;
    uint64_t multi_token_jobs = 0;
    uint64_t consumed_multi_token = 0;
    uint64_t prediction_graphs = 0;
    uint64_t predicted_candidates = 0;
    uint64_t repeated_candidates = 0;
    uint64_t reuse_within_1 = 0;
    uint64_t reuse_within_2 = 0;
    uint64_t reuse_within_4 = 0;
    uint64_t reuse_within_8 = 0;
    std::vector<uint64_t> last_prediction_graph;
    int64_t quantize_us = 0;
    int64_t compute_us = 0;
    int64_t worker_queue_us = 0;
    int64_t router_wait_us = 0;
    int64_t router_to_compute_us = 0;
    int64_t result_latency_us = 0;
    int64_t claim_wait_us = 0;
    int64_t fetch_wait_us = 0;
    int64_t result_copy_us = 0;
    uint64_t diagnostic_jobs = 0;
    uint64_t device_quantized_rows = 0;
    uint64_t computed_candidates = 0;
    uint64_t returned_bytes = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t cache_evictions = 0;
    uint64_t claim_waits = 0;
    uint64_t fetch_waits = 0;
    double input_d2h_ms = 0.0;
    double device_quant_ms = 0.0;
    double input_h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double output_d2h_ms = 0.0;
};

static constexpr int ggml_cuda_expert_bridge_max_layers = 4;
static ggml_cuda_expert_bridge_state g_expert_bridges[ggml_cuda_expert_bridge_max_layers];
static int g_expert_bridge_count = 0;
static bool g_expert_bridge_loaded = false;
static std::string g_expert_bridge_json_path;
static thread_local ggml_cuda_expert_bridge_state * g_expert_bridge_current = nullptr;

#define g_expert_bridge (*g_expert_bridge_current)

static void ggml_cuda_expert_bridge_load();

static bool ggml_cuda_expert_bridge_env_has_layer(const char * name, int layer) {
    const char * cursor = getenv(name);
    if (!cursor || !cursor[0]) return false;
    while (*cursor) {
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        char * end = nullptr;
        errno = 0;
        const long parsed = strtol(cursor, &end, 10);
        if (errno || !end || end == cursor || parsed < 0 || parsed > INT32_MAX) return false;
        if (parsed == layer) return true;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        if (*cursor == '\0') break;
        if (*cursor != ',') return false;
        ++cursor;
    }
    return false;
}

static void ggml_cuda_expert_bridge_start_job_locked(
        const int * experts, int count, int predicted_token) {
    if (count <= 0) return;
    if (g_expert_bridge.recurrence) {
        g_expert_bridge.predictor_callbacks++;
        g_expert_bridge.last_predictor_us = ggml_time_us();
    }
    const uint64_t graph = ++g_expert_bridge.prediction_graphs;
    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        const uint64_t previous = g_expert_bridge.last_prediction_graph[(size_t) expert];
        g_expert_bridge.predicted_candidates++;
        if (previous > 0) {
            const uint64_t distance = graph - previous;
            g_expert_bridge.repeated_candidates++;
            if (distance <= 1) g_expert_bridge.reuse_within_1++;
            if (distance <= 2) g_expert_bridge.reuse_within_2++;
            if (distance <= 4) g_expert_bridge.reuse_within_4++;
            if (distance <= 8) g_expert_bridge.reuse_within_8++;
        }
        g_expert_bridge.last_prediction_graph[(size_t) expert] = graph;
    }
    g_expert_bridge.job_active = true;
    g_expert_bridge.copy_requested = true;
    g_expert_bridge.candidate_count = count;
    for (int i = 0; i < count; ++i) {
        g_expert_bridge.predicted_experts[i] = experts[i];
        g_expert_bridge.actual_hits[i] = false;
    }
    g_expert_bridge.predicted_token = predicted_token;
    g_expert_bridge.job_start_us = ggml_time_us();
    g_expert_bridge.cv.notify_one();
}

static void ggml_cuda_expert_bridge_write_json() {
    if (g_expert_bridge_count == 0 || g_expert_bridge_json_path.empty()) return;
    FILE * file = fopen(g_expert_bridge_json_path.c_str(), "w");
    if (!file) return;
    fputs("{\n  \"schema\":\"llama-wackmall-cuda-transfer-bridge-v6\",\n  \"layers\":[\n", file);
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        ggml_cuda_expert_bridge_state & state = g_expert_bridges[i];
        std::lock_guard<std::mutex> lock(state.mutex);
        if (i > 0) fputs(",\n", file);
        fprintf(file,
                "    {\"layer\":%d,\"candidate_limit\":%d,\"prediction_mode\":\"%s\","
                "\"predictor_callbacks\":%llu,\"router_callbacks\":%llu,"
                "\"paired_callbacks\":%llu,\"readback_bytes\":%llu,\"lead_ms\":%.3f,"
                "\"predictor_token_rows\":%llu,\"router_token_rows\":%llu,"
                "\"input_token_rows\":%llu,\"copy_batches\":%llu,\"copies\":%llu,"
                "\"useful_copies\":%llu,\"late_copies\":%llu,"
                "\"skipped_predictions\":%llu,\"copied_bytes\":%llu,"
                "\"staging_ms\":%.3f,\"transfer_ms\":%.3f,\"exposed_wait_ms\":%.3f,"
                "\"consume\":%s,\"verify\":%s,\"consumed_gate_up\":%llu,"
                "\"multi_token_jobs\":%llu,\"consumed_multi_token\":%llu,"
                "\"prediction_graphs\":%llu,\"predicted_candidates\":%llu,"
                "\"repeated_candidates\":%llu,\"reuse_within_1\":%llu,"
                "\"reuse_within_2\":%llu,\"reuse_within_4\":%llu,\"reuse_within_8\":%llu,"
                "\"quantize_ms\":%.3f,\"compute_ms\":%.3f,"
                "\"telemetry\":%s,\"device_quant\":%s,\"hit_only\":%s,\"cache_slots\":%d,"
                "\"diagnostic_jobs\":%llu,\"device_quantized_rows\":%llu,"
                "\"computed_candidates\":%llu,\"returned_bytes\":%llu,"
                "\"cache_hits\":%llu,\"cache_misses\":%llu,\"cache_evictions\":%llu,"
                "\"worker_queue_ms\":%.3f,\"router_wait_ms\":%.3f,"
                "\"router_to_compute_ms\":%.3f,\"result_latency_ms\":%.3f,"
                "\"claim_waits\":%llu,\"claim_wait_ms\":%.3f,"
                "\"fetch_waits\":%llu,\"fetch_wait_ms\":%.3f,"
                "\"result_copy_ms\":%.3f,\"input_d2h_ms\":%.3f,\"device_quant_ms\":%.3f,"
                "\"input_h2d_ms\":%.3f,\"kernel_ms\":%.3f,"
                "\"output_d2h_ms\":%.3f}",
                state.layer, state.candidate_limit, state.recurrence ? "recurrence" : "lookahead",
                (unsigned long long) state.predictor_callbacks,
                (unsigned long long) state.router_callbacks,
                (unsigned long long) state.paired_callbacks,
                (unsigned long long) state.bytes,
                state.lead_us/1000.0,
                (unsigned long long) state.predictor_token_rows,
                (unsigned long long) state.router_token_rows,
                (unsigned long long) state.input_token_rows,
                (unsigned long long) state.copy_batches,
                (unsigned long long) state.copies,
                (unsigned long long) state.useful_copies,
                (unsigned long long) state.late_copies,
                (unsigned long long) state.skipped_predictions,
                (unsigned long long) state.copied_bytes,
                state.staging_us/1000.0,
                state.transfer_us/1000.0,
                state.exposed_wait_us/1000.0,
                state.consume ? "true" : "false",
                state.verify ? "true" : "false",
                (unsigned long long) state.consumed_gate_up,
                (unsigned long long) state.multi_token_jobs,
                (unsigned long long) state.consumed_multi_token,
                (unsigned long long) state.prediction_graphs,
                (unsigned long long) state.predicted_candidates,
                (unsigned long long) state.repeated_candidates,
                (unsigned long long) state.reuse_within_1,
                (unsigned long long) state.reuse_within_2,
                (unsigned long long) state.reuse_within_4,
                (unsigned long long) state.reuse_within_8,
                state.quantize_us/1000.0,
                state.compute_us/1000.0,
                state.telemetry ? "true" : "false",
                state.device_quant ? "true" : "false",
                state.hit_only ? "true" : "false",
                state.cache_slots,
                (unsigned long long) state.diagnostic_jobs,
                (unsigned long long) state.device_quantized_rows,
                (unsigned long long) state.computed_candidates,
                (unsigned long long) state.returned_bytes,
                (unsigned long long) state.cache_hits,
                (unsigned long long) state.cache_misses,
                (unsigned long long) state.cache_evictions,
                state.worker_queue_us/1000.0,
                state.router_wait_us/1000.0,
                state.router_to_compute_us/1000.0,
                state.result_latency_us/1000.0,
                (unsigned long long) state.claim_waits,
                state.claim_wait_us/1000.0,
                (unsigned long long) state.fetch_waits,
                state.fetch_wait_us/1000.0,
                state.result_copy_us/1000.0,
                state.input_d2h_ms,
                state.device_quant_ms,
                state.input_h2d_ms,
                state.kernel_ms,
                state.output_d2h_ms);
    }
    fputs("\n  ]\n}\n", file);
    fclose(file);
}

static void ggml_cuda_expert_bridge_finish_job_locked() {
    if (!g_expert_bridge.copy_done || !g_expert_bridge.router_known) return;
    if (g_expert_bridge.actual_hit_count > 0) {
        g_expert_bridge.useful_copies += g_expert_bridge.actual_hit_count;
        if (g_expert_bridge.copy_done_us > g_expert_bridge.router_us) {
            g_expert_bridge.late_copies += g_expert_bridge.actual_hit_count;
            g_expert_bridge.exposed_wait_us += g_expert_bridge.copy_done_us - g_expert_bridge.router_us;
        }
    }
    g_expert_bridge.job_active = false;
    g_expert_bridge.copy_done = false;
    g_expert_bridge.router_known = false;
    g_expert_bridge.actual_hit_count = 0;
    g_expert_bridge.pending_fetches = 0;
    g_expert_bridge.input_ready = false;
    g_expert_bridge.input_tokens = 0;
    g_expert_bridge.input_timing_pending = false;
    g_expert_bridge.input_timing_device_quant = false;
    g_expert_bridge.result_ready = false;
    for (int i = 0; i < ggml_cuda_expert_bridge_state::max_candidates; ++i) {
        g_expert_bridge.predicted_experts[i] = -1;
        g_expert_bridge.actual_hits[i] = false;
    }
    g_expert_bridge.candidate_count = 0;
    g_expert_bridge.predicted_token = -1;
    if (g_expert_bridge.recurrence && g_expert_bridge.queued_count > 0) {
        int experts[ggml_cuda_expert_bridge_state::max_candidates];
        const int count = g_expert_bridge.queued_count;
        for (int i = 0; i < count; ++i) {
            experts[i] = g_expert_bridge.queued_experts[i];
            g_expert_bridge.queued_experts[i] = -1;
        }
        g_expert_bridge.queued_count = 0;
        ggml_cuda_expert_bridge_start_job_locked(experts, count, -1);
    } else {
        g_expert_bridge.cv.notify_all();
    }
}

static int ggml_cuda_expert_bridge_nearest_int(float value) {
    float adjusted = value + 12582912.0f;
    int bits;
    memcpy(&bits, &adjusted, sizeof(bits));
    return (bits & 0x007fffff) - 0x00400000;
}

static void ggml_cuda_expert_bridge_quantize_q8_k_cpu() {
    const float * token_input = g_expert_bridge.input_host +
            (size_t) g_expert_bridge.predicted_token*g_expert_bridge.n_embd;
    for (int offset = 0; offset < g_expert_bridge.n_embd; offset += QK_K) {
        const float * input = token_input + offset;
        block_q8_K & output = g_expert_bridge.input_q8_host[offset/QK_K];
        float maximum = 0.0f;
        float absolute_maximum = 0.0f;
        for (int i = 0; i < QK_K; ++i) {
            const float absolute = fabsf(input[i]);
            if (absolute > absolute_maximum) {
                absolute_maximum = absolute;
                maximum = input[i];
            }
        }
        if (absolute_maximum == 0.0f) {
            output.d = 0.0f;
            memset(output.qs, 0, sizeof(output.qs));
            memset(output.bsums, 0, sizeof(output.bsums));
            continue;
        }
        const float inverse_scale = -127.0f/maximum;
        for (int i = 0; i < QK_K; ++i) {
            const int value = ggml_cuda_expert_bridge_nearest_int(inverse_scale*input[i]);
            output.qs[i] = (int8_t) std::min(127, value);
        }
        for (int group = 0; group < QK_K/16; ++group) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += output.qs[16*group + i];
            output.bsums[group] = (int16_t) sum;
        }
        output.d = 1.0f/inverse_scale;
    }
}

static void ggml_cuda_expert_bridge_worker(ggml_cuda_expert_bridge_state * state) {
    g_expert_bridge_current = state;
    CUDA_CHECK(cudaSetDevice(g_expert_bridge.device));
    std::unique_lock<std::mutex> lock(g_expert_bridge.mutex);
    while (true) {
        g_expert_bridge.cv.wait(lock, [] {
            return g_expert_bridge.stop || g_expert_bridge.copy_requested;
        });
        if (g_expert_bridge.stop) return;
        const int64_t worker_start_us = ggml_time_us();
        if (g_expert_bridge.telemetry && g_expert_bridge.job_start_us > 0 &&
                worker_start_us >= g_expert_bridge.job_start_us) {
            g_expert_bridge.worker_queue_us += worker_start_us - g_expert_bridge.job_start_us;
        }
        const int candidate_count = g_expert_bridge.candidate_count;
        int experts[ggml_cuda_expert_bridge_state::max_candidates];
        for (int i = 0; i < candidate_count; ++i) experts[i] = g_expert_bridge.predicted_experts[i];
        int candidate_slots[ggml_cuda_expert_bridge_state::max_candidates] = {};
        int missed_candidates[ggml_cuda_expert_bridge_state::max_candidates] = {};
        int missed_count = 0;
        if (g_expert_bridge.cache_slots > 0) {
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                int slot = -1;
                for (int i = 0; i < g_expert_bridge.cache_slots; ++i) {
                    if (g_expert_bridge.cache_experts[(size_t) i] == experts[candidate]) slot = i;
                }
                if (slot >= 0) {
                    g_expert_bridge.cache_hits++;
                } else {
                    g_expert_bridge.cache_misses++;
                    slot = 0;
                    for (int i = 0; i < g_expert_bridge.cache_slots; ++i) {
                        if (g_expert_bridge.cache_experts[(size_t) i] < 0) {
                            slot = i;
                            break;
                        }
                        if (g_expert_bridge.cache_ages[(size_t) i] <
                                g_expert_bridge.cache_ages[(size_t) slot]) {
                            slot = i;
                        }
                    }
                    if (g_expert_bridge.cache_experts[(size_t) slot] >= 0) {
                        g_expert_bridge.cache_evictions++;
                    }
                    g_expert_bridge.cache_experts[(size_t) slot] = experts[candidate];
                    missed_candidates[missed_count++] = candidate;
                }
                g_expert_bridge.cache_ages[(size_t) slot] = ++g_expert_bridge.cache_clock;
                candidate_slots[candidate] = slot;
            }
        } else {
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                candidate_slots[candidate] = candidate;
                missed_candidates[missed_count++] = candidate;
            }
        }
        g_expert_bridge.copy_requested = false;
        lock.unlock();

        const int64_t staging_start = ggml_time_us();
        const size_t expert_bytes = g_expert_bridge.gate_slice + g_expert_bridge.up_slice;
        for (int i = 0; i < missed_count; ++i) {
            const int candidate = missed_candidates[i];
            char * destination = g_expert_bridge.staging + (size_t) i*expert_bytes;
            memcpy(destination,
                    g_expert_bridge.gate_data + (size_t) experts[candidate]*g_expert_bridge.gate_slice,
                    g_expert_bridge.gate_slice);
            memcpy(destination + g_expert_bridge.gate_slice,
                    g_expert_bridge.up_data + (size_t) experts[candidate]*g_expert_bridge.up_slice,
                    g_expert_bridge.up_slice);
        }
        const int64_t staging_done = ggml_time_us();
        const size_t copy_bytes = (size_t) missed_count*expert_bytes;
        if (g_expert_bridge.cache_slots > 0) {
            for (int i = 0; i < missed_count; ++i) {
                const int slot = candidate_slots[missed_candidates[i]];
                CUDA_CHECK(cudaMemcpyAsync((char *) g_expert_bridge.device_scratch + (size_t) slot*expert_bytes,
                        g_expert_bridge.staging + (size_t) i*expert_bytes,
                        expert_bytes, cudaMemcpyHostToDevice, g_expert_bridge.copy_stream));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(g_expert_bridge.device_scratch, g_expert_bridge.staging,
                    copy_bytes, cudaMemcpyHostToDevice, g_expert_bridge.copy_stream));
        }
        if (missed_count > 0) CUDA_CHECK(cudaStreamSynchronize(g_expert_bridge.copy_stream));
        const int64_t copy_done_us = ggml_time_us();
        lock.lock();
        if (missed_count > 0) g_expert_bridge.copy_batches++;
        g_expert_bridge.copies += missed_count;
        g_expert_bridge.copied_bytes += copy_bytes;
        g_expert_bridge.staging_us += staging_done - staging_start;
        g_expert_bridge.transfer_us += copy_done_us - staging_done;
        g_expert_bridge.copy_done_us = copy_done_us;
        g_expert_bridge.copy_done = true;
        if (!g_expert_bridge.consume) {
            ggml_cuda_expert_bridge_finish_job_locked();
            continue;
        }

        const int64_t router_wait_start_us = ggml_time_us();
        g_expert_bridge.cv.wait(lock, [] {
            return g_expert_bridge.stop || g_expert_bridge.router_known;
        });
        if (g_expert_bridge.telemetry) {
            g_expert_bridge.router_wait_us += ggml_time_us() - router_wait_start_us;
        }
        if (g_expert_bridge.stop) return;
        if (g_expert_bridge.actual_hit_count == 0 || !g_expert_bridge.input_ready) {
            ggml_cuda_expert_bridge_finish_job_locked();
            continue;
        }
        const int64_t router_us = g_expert_bridge.router_us;
        const bool input_timing_pending = g_expert_bridge.telemetry &&
                g_expert_bridge.input_timing_pending;
        const bool input_timing_device_quant = g_expert_bridge.input_timing_device_quant;
        int compute_candidates[ggml_cuda_expert_bridge_state::max_candidates] = {};
        int compute_weight_slots[ggml_cuda_expert_bridge_state::max_candidates] = {};
        int compute_candidate_count = 0;
        if (g_expert_bridge.hit_only) {
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                if (g_expert_bridge.actual_hits[candidate]) {
                    compute_weight_slots[compute_candidate_count] = candidate_slots[candidate];
                    compute_candidates[compute_candidate_count++] = candidate;
                }
            }
        } else {
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                compute_weight_slots[compute_candidate_count] = candidate_slots[candidate];
                compute_candidates[compute_candidate_count++] = candidate;
            }
        }
        GGML_ASSERT(compute_candidate_count > 0);
        g_expert_bridge.input_timing_pending = false;
        g_expert_bridge.input_timing_device_quant = false;
        lock.unlock();

        const int64_t quantize_start = ggml_time_us();
        if (g_expert_bridge.telemetry && router_us > 0 && quantize_start >= router_us) {
            g_expert_bridge.router_to_compute_us += quantize_start - router_us;
        }
        if (input_timing_pending) {
            float elapsed_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms,
                    g_expert_bridge.input_d2h_start_event, g_expert_bridge.input_d2h_end_event));
            if (input_timing_device_quant) {
                g_expert_bridge.device_quant_ms += elapsed_ms;
            } else {
                g_expert_bridge.input_d2h_ms += elapsed_ms;
            }
        }
        if (!g_expert_bridge.device_quant) {
            ggml_cuda_expert_bridge_quantize_q8_k_cpu();
        }
        const int64_t quantize_done = ggml_time_us();
        const size_t input_bytes = (size_t) (g_expert_bridge.n_embd/QK_K)*sizeof(block_q8_K);
        if (g_expert_bridge.telemetry) {
            CUDA_CHECK(cudaEventRecord(g_expert_bridge.compute_start_event, g_expert_bridge.copy_stream));
        }
        block_q8_K * input_q8_device = g_expert_bridge.input_q8_device;
        if (g_expert_bridge.device_quant) {
            input_q8_device += (size_t) g_expert_bridge.predicted_token*g_expert_bridge.n_embd/QK_K;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(input_q8_device, g_expert_bridge.input_q8_host,
                    input_bytes, cudaMemcpyHostToDevice, g_expert_bridge.copy_stream));
        }
        if (g_expert_bridge.telemetry) {
            CUDA_CHECK(cudaEventRecord(g_expert_bridge.input_h2d_end_event, g_expert_bridge.copy_stream));
        }
        if (g_expert_bridge.hit_only || g_expert_bridge.cache_slots > 0) {
            ggml_cuda_expert_bridge_q4_k_q8_k_indexed(g_expert_bridge.device_scratch,
                    input_q8_device, g_expert_bridge.n_embd, g_expert_bridge.n_ff,
                    compute_weight_slots, compute_candidates, compute_candidate_count,
                    g_expert_bridge.output_device, g_expert_bridge.copy_stream);
        } else {
            ggml_cuda_expert_bridge_q4_k_q8_k(g_expert_bridge.device_scratch,
                    input_q8_device, g_expert_bridge.n_embd,
                    candidate_count*2*g_expert_bridge.n_ff,
                    g_expert_bridge.output_device, g_expert_bridge.copy_stream);
        }
        CUDA_CHECK(cudaGetLastError());
        if (g_expert_bridge.telemetry) {
            CUDA_CHECK(cudaEventRecord(g_expert_bridge.kernel_end_event, g_expert_bridge.copy_stream));
        }
        const size_t candidate_output_bytes = (size_t) 2*g_expert_bridge.n_ff*sizeof(float);
        if (g_expert_bridge.hit_only) {
            for (int i = 0; i < compute_candidate_count; ++i) {
                const size_t offset = (size_t) compute_candidates[i]*2*g_expert_bridge.n_ff;
                CUDA_CHECK(cudaMemcpyAsync(g_expert_bridge.output_host + offset,
                        g_expert_bridge.output_device + offset, candidate_output_bytes,
                        cudaMemcpyDeviceToHost, g_expert_bridge.copy_stream));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(g_expert_bridge.output_host, g_expert_bridge.output_device,
                    (size_t) candidate_count*candidate_output_bytes, cudaMemcpyDeviceToHost,
                    g_expert_bridge.copy_stream));
        }
        if (g_expert_bridge.telemetry) {
            CUDA_CHECK(cudaEventRecord(g_expert_bridge.output_d2h_end_event, g_expert_bridge.copy_stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(g_expert_bridge.copy_stream));
        const int64_t compute_done = ggml_time_us();

        if (g_expert_bridge.telemetry) {
            float elapsed_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms,
                    g_expert_bridge.compute_start_event, g_expert_bridge.input_h2d_end_event));
            g_expert_bridge.input_h2d_ms += elapsed_ms;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms,
                    g_expert_bridge.input_h2d_end_event, g_expert_bridge.kernel_end_event));
            g_expert_bridge.kernel_ms += elapsed_ms;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms,
                    g_expert_bridge.kernel_end_event, g_expert_bridge.output_d2h_end_event));
            g_expert_bridge.output_d2h_ms += elapsed_ms;
        }

        lock.lock();
        g_expert_bridge.quantize_us += quantize_done - quantize_start;
        g_expert_bridge.compute_us += compute_done - quantize_done;
        g_expert_bridge.computed_candidates += compute_candidate_count;
        g_expert_bridge.returned_bytes += (uint64_t) compute_candidate_count*candidate_output_bytes;
        if (g_expert_bridge.telemetry) {
            if (router_us > 0 && compute_done >= router_us) {
                g_expert_bridge.result_latency_us += compute_done - router_us;
            }
            g_expert_bridge.diagnostic_jobs++;
        }
        g_expert_bridge.result_ready = true;
        g_expert_bridge.cv.notify_all();
    }
}

static bool ggml_backend_cuda_expert_bridge_fetch_gate_up(
        int layer, int expert, int token, float * gate, float * up, int64_t n_ff) {
    g_expert_bridge_current = nullptr;
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        if (g_expert_bridges[i].layer == layer) g_expert_bridge_current = &g_expert_bridges[i];
    }
    if (!g_expert_bridge_current || !g_expert_bridge.consume ||
            n_ff != g_expert_bridge.n_ff || !gate || !up) {
        return false;
    }
    std::unique_lock<std::mutex> lock(g_expert_bridge.mutex);
    int candidate = -1;
    if (g_expert_bridge.job_active && token == g_expert_bridge.predicted_token) {
        for (int i = 0; i < g_expert_bridge.candidate_count; ++i) {
            if (g_expert_bridge.predicted_experts[i] == expert) candidate = i;
        }
    }
    if (candidate < 0 || !g_expert_bridge.actual_hits[candidate]) {
        return false;
    }
    const int64_t wait_start_us = ggml_time_us();
    g_expert_bridge.cv.wait(lock, [] {
        return g_expert_bridge.stop || !g_expert_bridge.job_active || g_expert_bridge.result_ready;
    });
    if (g_expert_bridge.telemetry) {
        g_expert_bridge.fetch_waits++;
        g_expert_bridge.fetch_wait_us += ggml_time_us() - wait_start_us;
    }
    if (!g_expert_bridge.result_ready) return false;
    const float * result = g_expert_bridge.output_host + (size_t) candidate*2*n_ff;
    const int64_t copy_start_us = ggml_time_us();
    memcpy(gate, result, (size_t) n_ff*sizeof(float));
    memcpy(up, result + n_ff, (size_t) n_ff*sizeof(float));
    if (g_expert_bridge.telemetry) {
        g_expert_bridge.result_copy_us += ggml_time_us() - copy_start_us;
    }
    g_expert_bridge.consumed_gate_up++;
    if (g_expert_bridge.router_tokens > 1) g_expert_bridge.consumed_multi_token++;
    GGML_ASSERT(g_expert_bridge.pending_fetches > 0);
    g_expert_bridge.pending_fetches--;
    if (g_expert_bridge.pending_fetches == 0) ggml_cuda_expert_bridge_finish_job_locked();
    return true;
}

static bool ggml_backend_cuda_expert_bridge_claim_gate_up(
        int layer, int expert, int token, int64_t n_ff) {
    g_expert_bridge_current = nullptr;
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        if (g_expert_bridges[i].layer == layer) g_expert_bridge_current = &g_expert_bridges[i];
    }
    if (!g_expert_bridge_current || !g_expert_bridge.consume || n_ff != g_expert_bridge.n_ff) {
        return false;
    }
    std::unique_lock<std::mutex> lock(g_expert_bridge.mutex);
    int candidate = -1;
    if (g_expert_bridge.job_active && token == g_expert_bridge.predicted_token) {
        for (int i = 0; i < g_expert_bridge.candidate_count; ++i) {
            if (g_expert_bridge.predicted_experts[i] == expert) candidate = i;
        }
    }
    if (candidate < 0) {
        return false;
    }
    const int64_t wait_start_us = ggml_time_us();
    g_expert_bridge.cv.wait(lock, [] {
        return g_expert_bridge.stop || !g_expert_bridge.job_active || g_expert_bridge.router_known;
    });
    if (g_expert_bridge.telemetry) {
        g_expert_bridge.claim_waits++;
        g_expert_bridge.claim_wait_us += ggml_time_us() - wait_start_us;
    }
    return g_expert_bridge.job_active && g_expert_bridge.actual_hits[candidate] &&
            g_expert_bridge.input_ready;
}

static void ggml_cuda_expert_bridge_cleanup() {
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        g_expert_bridge_current = &g_expert_bridges[i];
        {
            std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
            g_expert_bridge.stop = true;
            g_expert_bridge.cv.notify_all();
        }
    }
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        g_expert_bridge_current = &g_expert_bridges[i];
        if (g_expert_bridge.worker.joinable()) g_expert_bridge.worker.join();
        if (g_expert_bridge.registered) {
            CUDA_CHECK(cudaSetDevice(g_expert_bridge.device));
            CUDA_CHECK(cudaStreamDestroy(g_expert_bridge.copy_stream));
            if (g_expert_bridge.input_d2h_start_event) CUDA_CHECK(cudaEventDestroy(g_expert_bridge.input_d2h_start_event));
            if (g_expert_bridge.input_d2h_end_event) CUDA_CHECK(cudaEventDestroy(g_expert_bridge.input_d2h_end_event));
            if (g_expert_bridge.compute_start_event) CUDA_CHECK(cudaEventDestroy(g_expert_bridge.compute_start_event));
            if (g_expert_bridge.input_h2d_end_event) CUDA_CHECK(cudaEventDestroy(g_expert_bridge.input_h2d_end_event));
            if (g_expert_bridge.kernel_end_event) CUDA_CHECK(cudaEventDestroy(g_expert_bridge.kernel_end_event));
            if (g_expert_bridge.output_d2h_end_event) CUDA_CHECK(cudaEventDestroy(g_expert_bridge.output_d2h_end_event));
            if (g_expert_bridge.output_device) CUDA_CHECK(cudaFree(g_expert_bridge.output_device));
            if (g_expert_bridge.output_host) CUDA_CHECK(cudaFreeHost(g_expert_bridge.output_host));
            if (g_expert_bridge.input_q8_device) CUDA_CHECK(cudaFree(g_expert_bridge.input_q8_device));
            if (g_expert_bridge.input_q8_host) CUDA_CHECK(cudaFreeHost(g_expert_bridge.input_q8_host));
            if (g_expert_bridge.input_host) CUDA_CHECK(cudaFreeHost(g_expert_bridge.input_host));
            CUDA_CHECK(cudaFree(g_expert_bridge.device_scratch));
            CUDA_CHECK(cudaFreeHost(g_expert_bridge.staging));
        }
        if (g_expert_bridge.predictor_ids) CUDA_CHECK(cudaFreeHost(g_expert_bridge.predictor_ids));
        if (g_expert_bridge.router_ids) CUDA_CHECK(cudaFreeHost(g_expert_bridge.router_ids));
    }
}

static bool ggml_backend_cuda_expert_bridge_register(
        int layer, const void * gate_data, size_t gate_slice,
        const void * up_data, size_t up_slice,
        int n_expert, int weight_type, int n_embd, int n_ff, const uint8_t * cold_mask) {
    ggml_cuda_expert_bridge_load();
    g_expert_bridge_current = nullptr;
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        if (g_expert_bridges[i].layer == layer) g_expert_bridge_current = &g_expert_bridges[i];
    }
    if (!g_expert_bridge_current || !g_expert_bridge.enabled ||
            !gate_data || !up_data || !cold_mask || !gate_slice || !up_slice || n_expert <= 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
    if (g_expert_bridge.registered) return false;
    g_expert_bridge.gate_data = (const char *) gate_data;
    g_expert_bridge.up_data = (const char *) up_data;
    g_expert_bridge.gate_slice = gate_slice;
    g_expert_bridge.up_slice = up_slice;
    g_expert_bridge.n_expert = n_expert;
    g_expert_bridge.n_embd = n_embd;
    g_expert_bridge.n_ff = n_ff;
    g_expert_bridge.cold_mask.assign(cold_mask, cold_mask + n_expert);
    g_expert_bridge.last_prediction_graph.assign((size_t) n_expert, 0);
    const char * consume = getenv("GGML_CUDA_EXPERT_BRIDGE_CONSUME");
    g_expert_bridge.consume = consume && strcmp(consume, "1") == 0 &&
        weight_type == GGML_TYPE_Q4_K && n_embd > 0 && n_embd % QK_K == 0 && n_ff > 0 &&
        gate_slice == ggml_row_size(GGML_TYPE_Q4_K, n_embd)*(size_t) n_ff &&
        up_slice == ggml_row_size(GGML_TYPE_Q4_K, n_embd)*(size_t) n_ff;
    const char * verify = getenv("GGML_CUDA_EXPERT_BRIDGE_VERIFY");
    g_expert_bridge.verify = g_expert_bridge.consume && verify && strcmp(verify, "1") == 0;
    const char * telemetry = getenv("GGML_CUDA_EXPERT_BRIDGE_TELEMETRY");
    g_expert_bridge.telemetry = g_expert_bridge.consume && telemetry && strcmp(telemetry, "1") == 0;
    const char * device_quant = getenv("GGML_CUDA_EXPERT_BRIDGE_DEVICE_QUANT");
    g_expert_bridge.device_quant = g_expert_bridge.consume && device_quant && strcmp(device_quant, "1") == 0;
    const char * hit_only = getenv("GGML_CUDA_EXPERT_BRIDGE_HIT_ONLY");
    g_expert_bridge.hit_only = g_expert_bridge.consume && hit_only && strcmp(hit_only, "1") == 0;
    const char * recurrence = getenv("GGML_CUDA_EXPERT_BRIDGE_RECURRENCE");
    bool secondary_layer = false;
    for (int i = 1; i < g_expert_bridge_count; ++i) {
        if (&g_expert_bridges[i] == g_expert_bridge_current) secondary_layer = true;
    }
    g_expert_bridge.recurrence = secondary_layer || (recurrence && strcmp(recurrence, "1") == 0) ||
            ggml_cuda_expert_bridge_env_has_layer("GGML_CUDA_EXPERT_BRIDGE_RECURRENCE_LAYERS", layer);
    const char * device_quant_recurrence = getenv("GGML_CUDA_EXPERT_BRIDGE_DEVICE_QUANT_RECURRENCE");
    if (g_expert_bridge.recurrence &&
            (!device_quant_recurrence || strcmp(device_quant_recurrence, "1") != 0)) {
        g_expert_bridge.device_quant = false;
    }
    if (g_expert_bridge.recurrence) {
        if (const char * value = getenv("GGML_CUDA_EXPERT_BRIDGE_RECURRENCE_K")) {
            char * end = nullptr;
            errno = 0;
            const long parsed = strtol(value, &end, 10);
            if (!errno && end && *end == '\0' && parsed >= 1 &&
                    parsed <= ggml_cuda_expert_bridge_state::max_candidates) {
                g_expert_bridge.candidate_limit = (int) parsed;
            }
        }
    }
    if (ggml_cuda_expert_bridge_env_has_layer("GGML_CUDA_EXPERT_BRIDGE_CACHE_LAYERS", layer)) {
        if (const char * value = getenv("GGML_CUDA_EXPERT_BRIDGE_CACHE_SLOTS")) {
            char * end = nullptr;
            errno = 0;
            const long parsed = strtol(value, &end, 10);
            if (!errno && end && *end == '\0' && parsed >= g_expert_bridge.candidate_limit && parsed <= 16) {
                g_expert_bridge.cache_slots = (int) parsed;
                g_expert_bridge.cache_experts.assign((size_t) parsed, -1);
                g_expert_bridge.cache_ages.assign((size_t) parsed, 0);
            }
        }
    }
    const size_t bytes = gate_slice + up_slice;
    const size_t staging_bytes = (size_t) g_expert_bridge.candidate_limit*bytes;
    const size_t scratch_bytes = (size_t) (g_expert_bridge.cache_slots > 0 ?
            g_expert_bridge.cache_slots : g_expert_bridge.candidate_limit)*bytes;
    CUDA_CHECK(cudaGetDevice(&g_expert_bridge.device));
    CUDA_CHECK(cudaHostAlloc(&g_expert_bridge.staging, staging_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&g_expert_bridge.device_scratch, scratch_bytes));
    if (g_expert_bridge.consume) {
        const size_t input_q8_bytes = (size_t) (n_embd/QK_K)*sizeof(block_q8_K);
        if (!g_expert_bridge.device_quant) {
            CUDA_CHECK(cudaHostAlloc(&g_expert_bridge.input_host,
                    ggml_cuda_expert_bridge_state::max_tokens*(size_t) n_embd*sizeof(float),
                    cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&g_expert_bridge.input_q8_host,
                    input_q8_bytes, cudaHostAllocDefault));
        }
        CUDA_CHECK(cudaMalloc(&g_expert_bridge.input_q8_device,
                input_q8_bytes*(g_expert_bridge.device_quant ? ggml_cuda_expert_bridge_state::max_tokens : 1)));
        CUDA_CHECK(cudaHostAlloc(&g_expert_bridge.output_host,
                (size_t) g_expert_bridge.candidate_limit*2*n_ff*sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&g_expert_bridge.output_device,
                (size_t) g_expert_bridge.candidate_limit*2*n_ff*sizeof(float)));
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_expert_bridge.copy_stream, cudaStreamNonBlocking));
    if (g_expert_bridge.telemetry) {
        CUDA_CHECK(cudaEventCreate(&g_expert_bridge.input_d2h_start_event));
        CUDA_CHECK(cudaEventCreate(&g_expert_bridge.input_d2h_end_event));
        CUDA_CHECK(cudaEventCreate(&g_expert_bridge.compute_start_event));
        CUDA_CHECK(cudaEventCreate(&g_expert_bridge.input_h2d_end_event));
        CUDA_CHECK(cudaEventCreate(&g_expert_bridge.kernel_end_event));
        CUDA_CHECK(cudaEventCreate(&g_expert_bridge.output_d2h_end_event));
    }
    g_expert_bridge.registered = true;
    g_expert_bridge.worker = std::thread(ggml_cuda_expert_bridge_worker, g_expert_bridge_current);
    GGML_LOG_INFO("CUDA expert bridge: registered %.3f MiB Gate+Up scratch for layer %d; K=%d cache=%d consume=%s verify=%s telemetry=%s device_quant=%s hit_only=%s\n",
            scratch_bytes/(1024.0*1024.0), layer, g_expert_bridge.candidate_limit,
            g_expert_bridge.cache_slots,
            g_expert_bridge.consume ? "on" : "off", g_expert_bridge.verify ? "on" : "off",
            g_expert_bridge.telemetry ? "on" : "off", g_expert_bridge.device_quant ? "on" : "off",
            g_expert_bridge.hit_only ? "on" : "off");
    return true;
}

static void ggml_cuda_expert_bridge_load() {
    if (g_expert_bridge_loaded) return;
    g_expert_bridge_loaded = true;
    const char * layers = getenv("GGML_CUDA_EXPERT_BRIDGE_LAYERS");
    if (!layers || !layers[0]) layers = getenv("GGML_CUDA_EXPERT_BRIDGE_LAYER");
    const char * path = getenv("GGML_CUDA_EXPERT_BRIDGE_JSON");
    if (!layers || !path || !path[0]) return;
    int candidate_limit = 1;
    if (const char * value = getenv("GGML_CUDA_EXPERT_BRIDGE_K")) {
        char * k_end = nullptr;
        errno = 0;
        const long k = strtol(value, &k_end, 10);
        if (errno || !k_end || *k_end || k < 1 ||
                k > ggml_cuda_expert_bridge_state::max_candidates) {
            GGML_LOG_WARN("CUDA expert bridge: invalid GGML_CUDA_EXPERT_BRIDGE_K='%s'; using K=1\n", value);
        } else {
            candidate_limit = (int) k;
        }
    }
    const char * cursor = layers;
    while (*cursor && g_expert_bridge_count < ggml_cuda_expert_bridge_max_layers) {
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        char * end = nullptr;
        errno = 0;
        const long parsed = strtol(cursor, &end, 10);
        if (errno || !end || end == cursor || parsed < 0 || parsed > INT32_MAX) {
            GGML_LOG_WARN("CUDA expert bridge: invalid layer list '%s'; bridge disabled\n", layers);
            g_expert_bridge_count = 0;
            return;
        }
        cursor = end;
        while (*cursor == ' ' || *cursor == '\t') ++cursor;
        if (*cursor != '\0' && *cursor != ',') {
            GGML_LOG_WARN("CUDA expert bridge: invalid layer list '%s'; bridge disabled\n", layers);
            g_expert_bridge_count = 0;
            return;
        }
        bool duplicate = false;
        for (int i = 0; i < g_expert_bridge_count; ++i) {
            if (g_expert_bridges[i].layer == parsed) duplicate = true;
        }
        if (!duplicate) {
            ggml_cuda_expert_bridge_state & state = g_expert_bridges[g_expert_bridge_count++];
            state.layer = (int) parsed;
            state.candidate_limit = candidate_limit;
        }
        if (*cursor == ',') ++cursor;
    }
    while (*cursor == ' ' || *cursor == '\t') ++cursor;
    if (*cursor != '\0') {
        GGML_LOG_WARN("CUDA expert bridge: at most %d layers are supported; bridge disabled\n",
                ggml_cuda_expert_bridge_max_layers);
        g_expert_bridge_count = 0;
        return;
    }
    if (g_expert_bridge_count == 0) return;
    g_expert_bridge_json_path = path;
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        ggml_cuda_expert_bridge_state & state = g_expert_bridges[i];
        snprintf(state.predictor_name, sizeof(state.predictor_name),
                "lookahead_topk_snapshot-%d", state.layer);
        snprintf(state.router_name, sizeof(state.router_name),
                "lookahead_actual_topk_snapshot-%d", state.layer);
        CUDA_CHECK(cudaHostAlloc(&state.predictor_ids,
                state.predictor_capacity*sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&state.router_ids,
                state.router_capacity*sizeof(int32_t), cudaHostAllocDefault));
        state.enabled = true;
        GGML_LOG_INFO("CUDA expert bridge: layer=%d predictor=%s router=%s\n",
                state.layer, state.predictor_name, state.router_name);
    }
    atexit(ggml_cuda_expert_bridge_write_json);
    atexit(ggml_cuda_expert_bridge_cleanup);
}

static void CUDART_CB ggml_cuda_expert_bridge_predictor_ready(void * user_data) {
    g_expert_bridge_current = (ggml_cuda_expert_bridge_state *) user_data;
    std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
    g_expert_bridge.predictor_callbacks++;
    g_expert_bridge.last_predictor_us = ggml_time_us();
    if (!g_expert_bridge.registered) return;
    if (g_expert_bridge.job_active) {
        g_expert_bridge.skipped_predictions++;
        return;
    }
    int predicted_token = -1;
    int predicted_experts[ggml_cuda_expert_bridge_state::max_candidates] = { -1, -1, -1 };
    int candidate_count = 0;
    for (size_t token = g_expert_bridge.predictor_tokens; token-- > 0;) {
        for (size_t rank = 0; rank < g_expert_bridge.predictor_width; ++rank) {
            const size_t index = token*g_expert_bridge.predictor_width + rank;
            if (index >= g_expert_bridge.predictor_count) break;
            const int expert = g_expert_bridge.predictor_ids[index];
            if (expert >= 0 && expert < g_expert_bridge.n_expert &&
                    g_expert_bridge.cold_mask[(size_t) expert]) {
                bool duplicate = false;
                for (int i = 0; i < candidate_count; ++i) {
                    if (predicted_experts[i] == expert) duplicate = true;
                }
                if (duplicate) continue;
                predicted_experts[candidate_count++] = expert;
                predicted_token = (int) token;
                if (candidate_count == g_expert_bridge.candidate_limit) break;
            }
        }
        if (candidate_count > 0) break;
    }
    if (candidate_count == 0) return;
    if (g_expert_bridge.predictor_tokens > 1) g_expert_bridge.multi_token_jobs++;
    ggml_cuda_expert_bridge_start_job_locked(predicted_experts, candidate_count, predicted_token);
}

static void CUDART_CB ggml_cuda_expert_bridge_router_ready(void * user_data) {
    g_expert_bridge_current = (ggml_cuda_expert_bridge_state *) user_data;
    std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
    g_expert_bridge.router_callbacks++;
    const int64_t now = ggml_time_us();
    if (g_expert_bridge.last_predictor_us > 0 && now >= g_expert_bridge.last_predictor_us) {
        g_expert_bridge.paired_callbacks++;
        g_expert_bridge.lead_us += now - g_expert_bridge.last_predictor_us;
        g_expert_bridge.last_predictor_us = 0;
    }
    if (g_expert_bridge.recurrence) {
        g_expert_bridge.queued_count = 0;
        for (size_t token = g_expert_bridge.router_tokens; token-- > 0;) {
            const size_t begin = token*g_expert_bridge.router_width;
            const size_t end = std::min(begin + g_expert_bridge.router_width,
                    g_expert_bridge.router_count);
            for (size_t i = begin; i < end; ++i) {
                const int expert = g_expert_bridge.router_ids[i];
                if (expert < 0 || expert >= g_expert_bridge.n_expert ||
                        !g_expert_bridge.cold_mask[(size_t) expert]) {
                    continue;
                }
                bool duplicate = false;
                for (int candidate = 0; candidate < g_expert_bridge.queued_count; ++candidate) {
                    if (g_expert_bridge.queued_experts[candidate] == expert) duplicate = true;
                }
                if (duplicate) continue;
                g_expert_bridge.queued_experts[g_expert_bridge.queued_count++] = expert;
                if (g_expert_bridge.queued_count == g_expert_bridge.candidate_limit) break;
            }
            if (g_expert_bridge.queued_count > 0) break;
        }
    }
    if (g_expert_bridge.job_active) {
        g_expert_bridge.router_known = true;
        g_expert_bridge.router_us = now;
        if (g_expert_bridge.recurrence) {
            for (size_t token = g_expert_bridge.router_tokens; token-- > 0;) {
                bool hits[ggml_cuda_expert_bridge_state::max_candidates] = {};
                int hit_count = 0;
                const size_t begin = token*g_expert_bridge.router_width;
                const size_t end = std::min(begin + g_expert_bridge.router_width,
                        g_expert_bridge.router_count);
                for (int candidate = 0; candidate < g_expert_bridge.candidate_count; ++candidate) {
                    for (size_t i = begin; i < end; ++i) {
                        if (g_expert_bridge.router_ids[i] ==
                                g_expert_bridge.predicted_experts[candidate]) {
                            hits[candidate] = true;
                            hit_count++;
                            break;
                        }
                    }
                }
                if (hit_count > 0) {
                    g_expert_bridge.predicted_token = (int) token;
                    g_expert_bridge.actual_hit_count = hit_count;
                    for (int candidate = 0; candidate < g_expert_bridge.candidate_count; ++candidate) {
                        g_expert_bridge.actual_hits[candidate] = hits[candidate];
                    }
                    break;
                }
            }
        } else {
            const size_t token = (size_t) g_expert_bridge.predicted_token;
            if (token < g_expert_bridge.router_tokens &&
                    (!g_expert_bridge.consume || token < g_expert_bridge.input_tokens)) {
                const size_t begin = token*g_expert_bridge.router_width;
                const size_t end = std::min(begin + g_expert_bridge.router_width,
                        g_expert_bridge.router_count);
                for (int candidate = 0; candidate < g_expert_bridge.candidate_count; ++candidate) {
                    for (size_t i = begin; i < end; ++i) {
                        if (g_expert_bridge.router_ids[i] ==
                                g_expert_bridge.predicted_experts[candidate]) {
                            g_expert_bridge.actual_hits[candidate] = true;
                            g_expert_bridge.actual_hit_count++;
                            break;
                        }
                    }
                }
            }
        }
        if (g_expert_bridge.consume && (g_expert_bridge.predicted_token < 0 ||
                (size_t) g_expert_bridge.predicted_token >= g_expert_bridge.input_tokens)) {
            g_expert_bridge.input_ready = false;
        }
        if (g_expert_bridge.recurrence && g_expert_bridge.router_tokens > 1) {
            g_expert_bridge.multi_token_jobs++;
        }
        g_expert_bridge.pending_fetches = g_expert_bridge.input_ready ?
                g_expert_bridge.actual_hit_count : 0;
        g_expert_bridge.cv.notify_all();
        if (!g_expert_bridge.consume) ggml_cuda_expert_bridge_finish_job_locked();
    } else if (g_expert_bridge.recurrence && g_expert_bridge.queued_count > 0) {
        int experts[ggml_cuda_expert_bridge_state::max_candidates];
        const int count = g_expert_bridge.queued_count;
        for (int i = 0; i < count; ++i) {
            experts[i] = g_expert_bridge.queued_experts[i];
            g_expert_bridge.queued_experts[i] = -1;
        }
        g_expert_bridge.queued_count = 0;
        ggml_cuda_expert_bridge_start_job_locked(experts, count, -1);
    }
}

static void ggml_cuda_expert_bridge_observe(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_tensor * node) {
    ggml_cuda_expert_bridge_load();
    if (g_expert_bridge_count == 0 || !node || !node->data) return;
    if (node->type != GGML_TYPE_I32 || node->ne[0] <= 0) return;
    if (node->ne[2] != 1 || node->ne[3] != 1) return;
    g_expert_bridge_current = nullptr;
    for (int i = 0; i < g_expert_bridge_count; ++i) {
        if (strcmp(node->name, g_expert_bridges[i].predictor_name) == 0 ||
                strcmp(node->name, g_expert_bridges[i].router_name) == 0) {
            g_expert_bridge_current = &g_expert_bridges[i];
            break;
        }
    }
    if (!g_expert_bridge_current) return;
    const size_t element_count = (size_t) ggml_nelements(node);
    const size_t width = (size_t) node->ne[0];
    const size_t tokens = element_count/width;
    if (tokens == 0 || tokens > ggml_cuda_expert_bridge_state::max_tokens ||
            element_count > ggml_cuda_expert_bridge_state::id_capacity) {
        return;
    }
    void * host = nullptr;
    cudaHostFn_t callback = nullptr;
    size_t capacity = 0;
    if (strcmp(node->name, g_expert_bridge.predictor_name) == 0) {
        host = g_expert_bridge.predictor_ids;
        capacity = g_expert_bridge.predictor_capacity;
        callback = ggml_cuda_expert_bridge_predictor_ready;
    } else if (strcmp(node->name, g_expert_bridge.router_name) == 0) {
        host = g_expert_bridge.router_ids;
        capacity = g_expert_bridge.router_capacity;
        callback = ggml_cuda_expert_bridge_router_ready;
        if (g_expert_bridge.consume && g_expert_bridge.registered) {
            char gate_name[64];
            snprintf(gate_name, sizeof(gate_name), "ffn_moe_gate-%d", g_expert_bridge.layer);
            ggml_tensor * input = nullptr;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                ggml_tensor * candidate = cgraph->nodes[i];
                if (strcmp(candidate->name, gate_name) == 0 &&
                        candidate->op == GGML_OP_MUL_MAT_ID && candidate->src[1] &&
                        candidate->src[1]->type == GGML_TYPE_F32 &&
                        ggml_nelements(candidate->src[1]) % g_expert_bridge.n_embd == 0 &&
                        ggml_nelements(candidate->src[1])/g_expert_bridge.n_embd <=
                                (int64_t) ggml_cuda_expert_bridge_state::max_tokens &&
                        ggml_is_contiguous(candidate->src[1])) {
                    input = candidate->src[1];
                    break;
                }
            }
            const size_t input_tokens = input ?
                    (size_t) ggml_nelements(input)/g_expert_bridge.n_embd : 0;
            int predicted_token = -1;
            bool recurrence_job = false;
            {
                std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
                if (g_expert_bridge.job_active) predicted_token = g_expert_bridge.predicted_token;
                recurrence_job = g_expert_bridge.recurrence && g_expert_bridge.job_active;
                g_expert_bridge.input_ready = input != nullptr && g_expert_bridge.job_active &&
                        (recurrence_job || (predicted_token >= 0 && (size_t) predicted_token < input_tokens));
                g_expert_bridge.input_tokens = input_tokens;
                g_expert_bridge.input_token_rows += input_tokens;
            }
            const bool predicted_input = predicted_token >= 0 && (size_t) predicted_token < input_tokens;
            if (input && (recurrence_job || predicted_input)) {
                const size_t first_token = recurrence_job ? 0 : (size_t) predicted_token;
                const size_t prepared_tokens = recurrence_job ? input_tokens : 1;
                const size_t input_bytes = prepared_tokens*(size_t) g_expert_bridge.n_embd*sizeof(float);
                if (g_expert_bridge.telemetry) {
                    CUDA_CHECK(cudaEventRecord(g_expert_bridge.input_d2h_start_event, cuda_ctx->stream()));
                }
                if (g_expert_bridge.device_quant) {
                    const float * source = (const float *) input->data + first_token*g_expert_bridge.n_embd;
                    block_q8_K * destination = g_expert_bridge.input_q8_device +
                            first_token*(size_t) g_expert_bridge.n_embd/QK_K;
                    ggml_cuda_expert_bridge_quantize_q8_k(source, destination,
                            g_expert_bridge.n_embd, (int) prepared_tokens, cuda_ctx->stream());
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(g_expert_bridge.input_host +
                                first_token*g_expert_bridge.n_embd,
                            (const float *) input->data + first_token*g_expert_bridge.n_embd,
                            input_bytes, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
                }
                if (g_expert_bridge.telemetry) {
                    CUDA_CHECK(cudaEventRecord(g_expert_bridge.input_d2h_end_event, cuda_ctx->stream()));
                }
                std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
                if (g_expert_bridge.device_quant) {
                    g_expert_bridge.device_quantized_rows += prepared_tokens;
                } else {
                    g_expert_bridge.bytes += input_bytes;
                }
                g_expert_bridge.input_timing_pending = g_expert_bridge.telemetry;
                g_expert_bridge.input_timing_device_quant = g_expert_bridge.device_quant;
            }
        }
    } else {
        return;
    }
    const size_t bytes = element_count*sizeof(int32_t);
    if (bytes > capacity*sizeof(int32_t)) return;
    {
        std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
        if (host == g_expert_bridge.predictor_ids) {
            g_expert_bridge.predictor_count = bytes/sizeof(int32_t);
            g_expert_bridge.predictor_width = width;
            g_expert_bridge.predictor_tokens = tokens;
            g_expert_bridge.predictor_token_rows += tokens;
        } else {
            g_expert_bridge.router_count = bytes/sizeof(int32_t);
            g_expert_bridge.router_width = width;
            g_expert_bridge.router_tokens = tokens;
            g_expert_bridge.router_token_rows += tokens;
        }
    }
    CUDA_CHECK(cudaMemcpy2DAsync(host, width*sizeof(int32_t), node->data, node->nb[1],
            width*sizeof(int32_t), tokens, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
    CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), callback, g_expert_bridge_current));
    {
        std::lock_guard<std::mutex> lock(g_expert_bridge.mutex);
        g_expert_bridge.bytes += bytes;
    }
}

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
#if defined(GGML_USE_HIP)
        info.devices[id].integrated = prop.integrated;
#else
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
#endif
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }
        info.devices[id].slow_mma = !turing_devices_without_mma.empty() && turing_devices_without_mma.back().first == id;
        if (const char * env = getenv("GGML_CUDA_SLOW_MMA")) {
            info.devices[id].slow_mma = atoi(env) != 0;
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// GGML_CUDA_MEM_TRACE=1 logs every device buffer, pool growth and graph instantiation
// with the free VRAM; "other" is what the driver holds outside of ggml's own allocations.
static std::atomic<int64_t> g_cuda_trace_buffers{0};
static std::atomic<int64_t> g_cuda_trace_pools{0};

static bool ggml_cuda_mem_trace_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MEM_TRACE");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

static void ggml_cuda_mem_trace(const char * what, int64_t delta, const void * owner, int64_t aux) {
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const double mib = 1024.0 * 1024.0;
    const int64_t buffers = g_cuda_trace_buffers.load();
    const int64_t pools   = g_cuda_trace_pools.load();
    const int64_t other   = (int64_t) total_b - (int64_t) free_b - buffers - pools;
    GGML_LOG_INFO("cuda_mem: %-12s %+9.2f MiB %p aux=%lld | buffers %.2f pools %.2f other %.2f free %.2f MiB\n",
        what, delta / mib, owner, (long long) aux, buffers / mib, pools / mib, other / mib, free_b / mib);
}

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                if (ggml_cuda_mem_trace_enabled()) {
                    g_cuda_trace_pools -= (int64_t) b.size;
                }
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            GGML_LOG_ERROR(GGML_CUDA_NAME " pool[%d]: failed to allocate %.2f MiB: %s\n",
                device, look_ahead_size / (1024.0 * 1024.0), cudaGetErrorString(err));
            return nullptr;
        }
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
        if (ggml_cuda_mem_trace_enabled()) {
            g_cuda_trace_pools += (int64_t) look_ahead_size;
            ggml_cuda_mem_trace("pool_leg", (int64_t) look_ahead_size, this, (int64_t) pool_size);
        }
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        if (ggml_cuda_mem_trace_enabled()) {
            g_cuda_trace_pools -= (int64_t) size;
        }
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
            if (ggml_cuda_mem_trace_enabled()) {
                g_cuda_trace_pools -= (int64_t) pool_size;
                ggml_cuda_mem_trace("pool_vmm_del", -(int64_t) pool_size, this, 0);
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CUresult err = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (err != CUDA_SUCCESS) {
                const char * err_str = nullptr;
                cuGetErrorString(err, &err_str);
                GGML_LOG_ERROR("%s: cuMemCreate %.2f MiB failed: %s\n",
                    __func__, reserve_size / (1024.0 * 1024.0), err_str ? err_str : "unknown");
                return nullptr;
            }

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;
            if (ggml_cuda_mem_trace_enabled()) {
                g_cuda_trace_pools += (int64_t) reserve_size;
                ggml_cuda_mem_trace("pool_vmm", (int64_t) reserve_size, this, (int64_t) pool_size);
            }

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
    if (ggml_cuda_mem_trace_enabled()) {
        ggml_cuda_mem_trace("pool_new", 0, nullptr, stream_no);
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    ggml_cuda_set_device(device);
    if (host_flag != nullptr) {
        CUDA_CHECK(cudaFreeHost(const_cast<uint32_t *>(host_flag)));
        host_flag = nullptr;
    }
    delete graph_fusion;
    graph_fusion = nullptr;
    if (input_staging != nullptr) {
        CUDA_CHECK(cudaFreeHost(input_staging));
        CUDA_CHECK(cudaFree(input_scratch));
        input_staging = nullptr;
        input_scratch = nullptr;
    }
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
        if (exl3_int8_counter_storage[j] != nullptr) {
            CUDA_CHECK(cudaFree(exl3_int8_counter_storage[j]));
            exl3_int8_counter_storage[j] = nullptr;
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (cublas_workspaces[i][j] != nullptr) {
                ggml_cuda_set_device(i);
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}

// With the default workspace pool, cuBLAS allocates a new workspace (4 MiB below Hopper) for every
// stream capture and keeps it until cublasDestroy: each CUDA graph holding a GEMM (e.g. an F32 matmul
// in a 17-token verify batch) pins 4 MiB for the life of the context, also after the graph is evicted.
// A fixed workspace per stream stops that. GGML_CUDA_CUBLAS_WORKSPACE_MIB sets its size, 0 keeps
// the default pool.
[[maybe_unused]] static size_t ggml_cuda_cublas_workspace_size(int device) {
    static const long env_mib = [] {
        const char * env = getenv("GGML_CUDA_CUBLAS_WORKSPACE_MIB");
        return env != nullptr ? atol(env) : -1l;
    }();
    if (env_mib >= 0) {
        return (size_t) env_mib * 1024 * 1024;
    }
    // the size of cuBLAS's own default pool
    return (size_t) (ggml_cuda_info().devices[device].cc >= GGML_CUDA_CC_HOPPER ? 32 : 4) * 1024 * 1024;
}

void ggml_backend_cuda_context::cublas_set_stream(int device, cudaStream_t stream) {
    cublasHandle_t handle = cublas_handle(device);
    CUBLAS_CHECK(cublasSetStream(handle, stream));
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(handle);
    return;
#else
    const size_t ws_size = ggml_cuda_cublas_workspace_size(device);
    if (ws_size == 0) {
        return;
    }
    int slot = -1;
    for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
        if (streams[device][i] == stream) {
            slot = i;
            break;
        }
    }
    if (slot < 0 || cublas_workspace_failed[device][slot]) {
        return; // a stream this context does not own keeps the default pool
    }
    void *& ws = cublas_workspaces[device][slot];
    if (ws == nullptr) {
        ggml_cuda_set_device(device);
        if (cudaMalloc(&ws, ws_size) != cudaSuccess) {
            (void) cudaGetLastError();
            ws = nullptr;
            cublas_workspace_failed[device][slot] = true;
            GGML_LOG_WARN("%s: no %zu MiB cuBLAS workspace for stream %d, using the default pool\n",
                __func__, ws_size / (1024 * 1024), slot);
            return;
        }
        if (ggml_cuda_mem_trace_enabled()) {
            g_cuda_trace_buffers += (int64_t) ws_size;
            ggml_cuda_mem_trace("cublas_ws", (int64_t) ws_size, ws, slot);
        }
    }
    CUBLAS_CHECK(cublasSetWorkspace(handle, ws, ws_size));
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// Freeing device or pinned memory waits until the device is idle and blocks other driver calls meanwhile. While a stream
// waits for the host (ggml_backend_cuda_flag_wait) that never happens, when the thread that has to set the flag needs the
// driver too. The mutex is held from the wait to the flag, buffers of other threads are freed before or after.
static std::mutex ggml_cuda_host_wait_mutex;

// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    size_t size = 0;
    bool owned = true; // false: a region of another buffer (ggml_backend_cuda_buffer_alias)

#if defined(GGML_USE_VMM)
    // ggml_backend_chunked: dev_ptr is an address range of n_maps mapped chunks; handles are those allocated here
    size_t chunk_size = 0;
    size_t n_maps     = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
#endif

    ~ggml_backend_cuda_buffer_context() {
#if defined(GGML_USE_VMM)
        if (chunk_size > 0) {
            std::lock_guard<std::mutex> lock(ggml_cuda_host_wait_mutex);
            for (size_t i = 0; i < n_maps; ++i) {
                CU_CHECK(cuMemUnmap((CUdeviceptr) dev_ptr + i*chunk_size, chunk_size));
            }
            for (auto & h : handles) {
                CU_CHECK(cuMemRelease(h));
            }
            CU_CHECK(cuMemAddressFree((CUdeviceptr) dev_ptr, size));
            if (ggml_cuda_mem_trace_enabled() && !handles.empty()) {
                g_cuda_trace_buffers -= (int64_t) (handles.size()*chunk_size);
                ggml_cuda_mem_trace("chunks_free", -(int64_t) (handles.size()*chunk_size), dev_ptr, 0);
            }
            return;
        }
#endif
        if (!owned) {
            return;
        }
        std::lock_guard<std::mutex> lock(ggml_cuda_host_wait_mutex);
        CUDA_CHECK(cudaFree(dev_ptr));
        if (ggml_cuda_mem_trace_enabled()) {
            g_cuda_trace_buffers -= (int64_t) size;
            ggml_cuda_mem_trace("buf_free", -(int64_t) size, dev_ptr, 0);
        }
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);
    ctx->size = size;
    if (ggml_cuda_mem_trace_enabled()) {
        g_cuda_trace_buffers += (int64_t) size;
        ggml_cuda_mem_trace("buf_alloc", (int64_t) size, dev_ptr, 0);
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// A buffer over [base, base + size) of another CUDA buffer. Freeing it leaves the memory with its owner, which
// must outlive it. Reached through get_proc_address("ggml_backend_cuda_buffer_alias").
static ggml_backend_buffer_t ggml_backend_cuda_buffer_alias(ggml_backend_buffer_t parent, void * base, size_t size) {
    GGML_ASSERT(parent != nullptr && ggml_backend_buffer_is_cuda(parent));
    ggml_backend_cuda_buffer_context * parent_ctx = (ggml_backend_cuda_buffer_context *) parent->context;
    GGML_ASSERT((char *) base >= (char *) parent_ctx->dev_ptr &&
            (char *) base + size <= (char *) parent_ctx->dev_ptr + parent->size);

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(parent_ctx->device, base);
    ctx->owned = false;

    return ggml_backend_buffer_init(parent->buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// chunked buffers (ggml_backend_chunked): one allocation per chunk, so any chunk can be mapped a second time

static size_t ggml_backend_cuda_chunk_size(ggml_backend_buffer_type_t buft) {
#if defined(GGML_USE_VMM)
    if (!buft || !ggml_backend_buft_is_cuda(buft)) {
        return 0;
    }
    const auto & info = ggml_cuda_info().devices[((ggml_backend_cuda_buffer_type_context *) buft->context)->device];
    return info.vmm ? info.vmm_granularity : 0;
#else
    GGML_UNUSED(buft);
    return 0;
#endif
}

#if defined(GGML_USE_VMM)
// maps new chunks (refs == nullptr) or chunks of other buffers to one address range
static ggml_backend_buffer_t ggml_backend_cuda_chunks_map(ggml_backend_buffer_type_t buft, const ggml_backend_chunk_ref * refs, size_t n) {
    const size_t cs = ggml_backend_cuda_chunk_size(buft);
    if (cs == 0 || n == 0) {
        return nullptr;
    }
    const int device = ((ggml_backend_cuda_buffer_type_context *) buft->context)->device;
    ggml_cuda_set_device(device);

    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = ggml_cuda_get_physical_device(device);

    CUdeviceptr base = 0;
    if (cuMemAddressReserve(&base, n*cs, 0, 0, 0) != CUDA_SUCCESS) {
        return nullptr;
    }
    auto * ctx = new ggml_backend_cuda_buffer_context(device, (void *) base);
    ctx->size       = n*cs;
    ctx->chunk_size = cs;

    CUresult err = CUDA_SUCCESS;
    for (size_t i = 0; i < n && err == CUDA_SUCCESS; ++i) {
        CUmemGenericAllocationHandle h;
        if (refs) {
            const auto * src = (const ggml_backend_cuda_buffer_context *) refs[i].buffer->context;
            GGML_ASSERT(ggml_backend_buffer_is_cuda(refs[i].buffer) && src->device == device && refs[i].chunk < src->handles.size());
            h = src->handles[refs[i].chunk];
        } else {
            err = cuMemCreate(&h, cs, &prop, 0);
            if (err != CUDA_SUCCESS) {
                break;
            }
            ctx->handles.push_back(h);
        }
        err = cuMemMap(base + i*cs, cs, 0, h, 0);
        ctx->n_maps += err == CUDA_SUCCESS;
    }
    if (err == CUDA_SUCCESS) {
        CUmemAccessDesc access = {};
        access.location = prop.location;
        access.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        err = cuMemSetAccess(base, n*cs, &access, 1);
    }
    if (ggml_cuda_mem_trace_enabled() && !ctx->handles.empty()) {
        g_cuda_trace_buffers += (int64_t) (ctx->handles.size()*cs);
        ggml_cuda_mem_trace("chunks_alloc", (int64_t) (ctx->handles.size()*cs), ctx->dev_ptr, 0);
    }
    if (err != CUDA_SUCCESS) {
        GGML_LOG_ERROR("%s: mapping %zu chunks of %zu MiB on device %d failed (%d)\n", __func__, n, cs >> 20, device, (int) err);
        delete ctx;
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, n*cs);
}
#endif

static ggml_backend_buffer_t ggml_backend_cuda_chunks_alloc(ggml_backend_buffer_type_t buft, size_t n_chunks) {
#if defined(GGML_USE_VMM)
    return ggml_backend_cuda_chunks_map(buft, nullptr, n_chunks);
#else
    GGML_UNUSED(buft); GGML_UNUSED(n_chunks);
    return nullptr;
#endif
}

static ggml_backend_buffer_t ggml_backend_cuda_chunks_alias(ggml_backend_buffer_type_t buft, const ggml_backend_chunk_ref * refs, size_t n_refs) {
#if defined(GGML_USE_VMM)
    return refs ? ggml_backend_cuda_chunks_map(buft, refs, n_refs) : nullptr;
#else
    GGML_UNUSED(buft); GGML_UNUSED(refs); GGML_UNUSED(n_refs);
    return nullptr;
#endif
}

static void ggml_backend_cuda_chunks_zero(ggml_backend_buffer_t buffer, size_t chunk, size_t n_chunks) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    const size_t cs = ggml_backend_cuda_chunk_size(buffer->buft);
    GGML_ASSERT((chunk + n_chunks)*cs <= buffer->size);
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) ctx->dev_ptr + chunk*cs, 0, n_chunks*cs, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_chunks_synchronize(ggml_backend_buffer_type_t buft) {
    ggml_cuda_set_device(((ggml_backend_cuda_buffer_type_context *) buft->context)->device);
    CUDA_CHECK(cudaDeviceSynchronize());
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> lock(ggml_cuda_host_wait_mutex);
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    ctx.cublas_set_stream(ctx.device, main_stream);

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    //
    // Also: on GTX 1660 Ti (Turing / driver 595) cublasSgemm has been observed
    // to fail with CUBLAS_STATUS_INVALID_VALUE (as cudaErrorInvalidValue) for
    // multi-token DFlash/MTP shapes, e.g.:
    //   shared_expert_gate  m=1  n=5 k=2048
    //   ssm_alpha           m=32 n=5 k=2048
    // Prefer MMVF for those batch widths (see ggml_cuda_should_use_mmvf). If
    // cuBLAS is still selected, retry with GemmEx before aborting.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        cublasStatus_t status = cublasSgemm(
                ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                (const float *) alpha, (const float *) src0_ptr, s01,
                                       (const float *) src1_ptr, s11,
                (const float *) beta,  (float       *) dst_ptr, ne0);
        if (status != CUBLAS_STATUS_SUCCESS) {
            GGML_LOG_WARN("cublasSgemm failed (status=%d, m=%lld n=%lld k=%lld); retrying cublasGemmEx for %s x %s → %s\n",
                    (int) status, (long long) ne01, (long long) ne11, (long long) ne10,
                    src0->name, src1->name, dst->name);
            status = cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, CUDA_R_32F, s01,
                           src1_ptr, CUDA_R_32F, s11,
                    beta,   dst_ptr, CUDA_R_32F, ne0,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
        }
        if (status != CUBLAS_STATUS_SUCCESS) {
            GGML_LOG_ERROR("cublasSgemm tensor diagnostic: src0='%s' type=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] ptr=%p converted=%p; "
                    "src1='%s' type=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] ptr=%p converted=%p; "
                    "dst='%s' ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] ptr=%p selected=%p; m=%lld n=%lld k=%lld lda=%lld ldb=%lld ldc=%lld\n",
                    src0->name, ggml_type_name(src0->type),
                    (long long) ne00, (long long) ne01, (long long) ne02, (long long) ne03,
                    nb00, nb01, nb02, nb03, src0->data, src0_ptr,
                    src1->name, ggml_type_name(src1->type),
                    (long long) ne10, (long long) ne11, (long long) ne12, (long long) ne13,
                    nb10, nb11, nb12, nb13, src1->data, src1_ptr,
                    dst->name,
                    (long long) ne0, (long long) ne1, (long long) ne2, (long long) ne3,
                    nb0, nb1, nb2, nb3, dst->data, dst_ptr,
                    (long long) ne01, (long long) ne11, (long long) ne10,
                    (long long) s01, (long long) s11, (long long) ne0);
        }
        CUBLAS_CHECK(status);
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
        compute_type = GGML_TYPE_F32;
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }
    // cuBLAS picks HMMA kernels for FP16 GEMMs, which are ~5x slower than SGEMM without tensor cores
    // and BF16 products round the other factor, which only pays with tensor cores
    if ((compute_type == GGML_TYPE_F16 || compute_type == GGML_TYPE_BF16) && ggml_cuda_info().devices[ctx.device].slow_mma) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    // EXL3 stores svh/suh in mul_mat src[2]/src[3]. Fused mmvq reads src[2] as expert ids.
    if ((ffn_up->src[0] && ggml_cuda_is_exl3(ffn_up->src[0]->type)) ||
        (ffn_gate->src[0] && ggml_cuda_is_exl3(ffn_gate->src[0]->type))) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 3> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, bool allow_multi_token_moe = false) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (src0 && ggml_cuda_is_exl3(src0->type)) {
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    static const bool multi_token_moe = getenv("GGML_CUDA_MOE_MULTI_FUSION") != nullptr &&
            std::atoi(getenv("GGML_CUDA_MOE_MULTI_FUSION"));
    const bool use_multi_token_moe = allow_multi_token_moe && multi_token_moe &&
            tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] >= 2 &&
            dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc);

    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1 && !use_multi_token_moe) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_is_exl3(src0->type)) {
        ggml_cuda_mul_mat_exl3(ctx, src0, src1, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    // Dense EXL3 never reaches this op. MoE keeps real ids in src[2] and scales in src[3]/src[4].
    if (ggml_cuda_is_exl3(src0->type)) {
        GGML_ASSERT(ggml_cuda_exl3_mul_mat_id_fast(dst));
        ggml_cuda_mul_mat_id_exl3(ctx, dst);
        return;
    }

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    // TODO: add asserts to verify this. should work with CUDA, HIP, etc.
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_MEAN:
            ggml_cuda_op_get_rows_mean(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_TURBO4_WHT:
            ggml_cuda_turbo4_wht(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_MHC_ROUTE:
            ggml_cuda_op_mhc_route(ctx, dst);
            break;
        case GGML_OP_MHC_MERGE:
            ggml_cuda_op_mhc_merge(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_ROUND_NVFP4:
            ggml_cuda_op_round_nvfp4(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    static const bool async_host_copy = getenv("GGML_CUDA_ASYNC_HOST_COPY") != nullptr &&
            std::atoi(getenv("GGML_CUDA_ASYNC_HOST_COPY")) != 0;

    // Scheduler split inputs allocated in the CUDA host buffer are page-locked
    // and remain alive until their copy slot is reused. Enqueue their H2D copy
    // on the destination compute stream so the following graph is ordered after
    // the copy without a host-side cudaStreamSynchronize().
    if (async_host_copy &&
        ggml_backend_dev_type(ggml_backend_get_device(backend_src)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
        ggml_backend_is_cuda(backend_dst) &&
        ggml_backend_buft_is_cuda_host(buf_src->buft) &&
        ggml_backend_buffer_is_cuda(buf_dst)) {
        ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
        ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

        if (cuda_ctx_dst->device != buf_ctx_dst->device) {
            return false;
        }

        // The pinned source may still be produced by an asynchronous CPU graph.
        ggml_backend_synchronize(backend_src);
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst),
                cudaMemcpyHostToDevice, cuda_ctx_dst->stream()));
        return true;
    }

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    if (cuda_ctx->curr_stream_no == 0) {
        cuda_ctx->input_in_flight = false; // the staged inputs are on the device
    }

    GGML_UNUSED(backend);
}

#define GGML_CUDA_INPUT_STAGING_BYTES (256u << 10)
#define GGML_CUDA_INPUT_MAX_SEGMENTS  64

struct ggml_cuda_input_segment {
    char *   dst;
    uint32_t offset; // of the data in the staging block
    uint32_t size;
};

static __global__ void input_scatter(const char * scratch) {
    const ggml_cuda_input_segment seg = ((const ggml_cuda_input_segment *) scratch)[blockIdx.x];
    const char * src = scratch + seg.offset;
    for (uint32_t i = threadIdx.x; i < seg.size; i += blockDim.x) {
        seg.dst[i] = src[i];
    }
}

// Brings the inputs collected by ggml_backend_cuda_set_tensor_staged to their tensors: one host to device copy of
// the staging block and one kernel, both on the compute stream in front of the graph that reads them.
static void ggml_backend_cuda_flush_staged(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (cuda_ctx->input_n_segments == 0) {
        return;
    }
    GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    CUDA_CHECK(cudaMemcpyAsync(cuda_ctx->input_scratch, cuda_ctx->input_staging, cuda_ctx->input_staging_used, cudaMemcpyHostToDevice, stream));
    input_scatter<<<cuda_ctx->input_n_segments, 256, 0, stream>>>(cuda_ctx->input_scratch);
    CUDA_CHECK(cudaGetLastError());
    cuda_ctx->input_n_segments   = 0;
    cuda_ctx->input_staging_used = 0;
    cuda_ctx->input_in_flight    = true;
}

// Takes a small host buffer over for a tensor of this backend; ggml_backend_cuda_flush_staged copies everything
// collected at once (the sched otherwise does one blocking copy per user input, ~8 us each). The caller may reuse
// its buffer at once. Returns false if the data does not fit, the caller then copies as before.
static bool ggml_backend_cuda_set_tensor_staged(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    const size_t table  = GGML_CUDA_INPUT_MAX_SEGMENTS * sizeof(ggml_cuda_input_segment);
    const size_t padded = GGML_PAD(size, 16);
    if (cuda_ctx->curr_stream_no != 0 || buf == nullptr || buf->buft != ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
            cuda_ctx->input_n_segments == GGML_CUDA_INPUT_MAX_SEGMENTS ||
            std::max(cuda_ctx->input_staging_used, table) + padded > GGML_CUDA_INPUT_STAGING_BYTES) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    if (cuda_ctx->input_staging == nullptr) {
        if (cudaMallocHost((void **) &cuda_ctx->input_staging, GGML_CUDA_INPUT_STAGING_BYTES) != cudaSuccess ||
                cudaMalloc((void **) &cuda_ctx->input_scratch, GGML_CUDA_INPUT_STAGING_BYTES) != cudaSuccess) {
            (void) cudaGetLastError();
            if (cuda_ctx->input_staging != nullptr) {
                CUDA_CHECK(cudaFreeHost(cuda_ctx->input_staging));
                cuda_ctx->input_staging = nullptr;
            }
            return false;
        }
    }
    if (cuda_ctx->input_in_flight) {
        // the copy of the previous block may still be queued
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        cuda_ctx->input_in_flight = false;
    }
    if (cuda_ctx->input_n_segments == 0) {
        cuda_ctx->input_staging_used = table;
    }
    ggml_cuda_input_segment * segments = (ggml_cuda_input_segment *) cuda_ctx->input_staging;
    segments[cuda_ctx->input_n_segments++] = { (char *) tensor->data, (uint32_t) cuda_ctx->input_staging_used, (uint32_t) size };
    memcpy(cuda_ctx->input_staging + cuda_ctx->input_staging_used, data, size);
    cuda_ctx->input_staging_used += padded;
    return true;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
// logs a graph instantiation that moved the driver-side memory by 1 MiB or more
static void ggml_cuda_graph_mem_trace(ggml_backend_cuda_context * cuda_ctx, cudaGraph_t cgraph) {
    static int64_t last_other = 0;
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const int64_t other = (int64_t) total_b - (int64_t) free_b - g_cuda_trace_buffers.load() - g_cuda_trace_pools.load();
    const int64_t delta = other - last_other;
    last_other = other;
    if (std::llabs(delta) < 1024 * 1024) {
        return;
    }
    int64_t n_inst = 0;
    for (const auto & [key, graph] : cuda_ctx->cuda_graphs) {
        n_inst += graph && graph->instance != nullptr;
    }
    size_t n_nodes = 0;
    if (cudaGraphGetNodes(cgraph, nullptr, &n_nodes) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    GGML_LOG_INFO("cuda_mem: graph_inst   %+9.2f MiB %p inst=%lld nodes=%zu | other %.2f free %.2f MiB\n",
        delta / (1024.0 * 1024.0), (void *) cuda_ctx, (long long) n_inst, n_nodes,
        other / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0));
}

static void ggml_cuda_evict_graphs(ggml_backend_cuda_context * cuda_ctx, const void * keep_key) {
    for (auto it = cuda_ctx->cuda_graphs.begin(); it != cuda_ctx->cuda_graphs.end(); ) {
        if (keep_key != nullptr && it->first == keep_key) {
            ++it;
        } else {
            it = cuda_ctx->cuda_graphs.erase(it);
        }
    }
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // Turbo4 GET_ROWS is currently used by the sparse KV-cache RoPE-shift
        // path.  Those graphs are transient (their row count and addresses
        // change with every prefix-reuse operation), so retaining a CUDA graph
        // executable for them only consumes VRAM and can prevent the regular
        // decode graph from being instantiated on memory-constrained GPUs.
        if (node->op == GGML_OP_GET_ROWS &&
            node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_TURBO4_K) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs for transient Turbo4 row gather\n", __func__);
#endif
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            const int mmvq_mmid_max = get_mmvq_mmid_max_batch(node->src[0]->type, cc);
            if (!ggml_is_quantized(node->src[0]->type) || node->ne[2] > mmvq_mmid_max) {
                // under these conditions, the mul_mat_id operation will need to synchronize the stream, so we cannot use CUDA graphs
                // TODO: figure out a way to enable for larger batch sizes, without hurting performance
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
        // Prefill and decode reuse the same ggml_cgraph / nodes[0] key.
        // A 1792-node prefill must not keep decode's captured executable.
        graph->warmup_complete = false;
        graph->disable_due_to_oom = false;
        if (graph->instance != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
            graph->instance = nullptr;
        }
        if (graph->graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph->graph));
            graph->graph = nullptr;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] != nullptr || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = gdn->src[0]->ne[0] * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.logit_bias      = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        } else if (args.sigmoid && nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]->src[0]) {
            // GGML_CUDA_TOPK_MOE_LOGIT_BIAS: 1 (default) also fuses the selection by logits + bias (Kolibri 1)
            static const bool logit_bias_on = getenv("GGML_CUDA_TOPK_MOE_LOGIT_BIAS") == nullptr || atoi(getenv("GGML_CUDA_TOPK_MOE_LOGIT_BIAS")) != 0;
            const ggml_tensor * b = nodes[node_idx]->src[1];
            if (!logit_bias_on || b->type != GGML_TYPE_F32 || ggml_nelements(b) != nodes[node_idx]->ne[0] || !ggml_is_contiguous(b)) {
                return false;
            }
            args.prob_bias  = true;
            args.logit_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        // GGML_CUDA_TOPK_MOE_NORM_EPS: also RESHAPE->SUM_ROWS->SCALE(1, eps)->DIV->RESHAPE (expert_weights_norm_eps)
        static const bool norm_eps_on = getenv("GGML_CUDA_TOPK_MOE_NORM_EPS") != nullptr && atoi(getenv("GGML_CUDA_TOPK_MOE_NORM_EPS")) != 0;
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        args.norm_eps = false;
        for (const ggml_op op : norm_ops) {
            const ggml_tensor * n = nodes[node_idx];
            const bool eps_form = op == GGML_OP_CLAMP && norm_eps_on && n->op == GGML_OP_SCALE &&
                ggml_get_op_params_f32(n, 0) == 1.0f && !args.delayed_softmax;
            if ((n->op == op || eps_form) && n->src[0] == nodes[node_idx - 1]) {
                args.norm_eps = args.norm_eps || eps_form;
                node_idx++;
            } else {
                args.norm = false;
                args.norm_eps = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const ggml_tensor * staged_src = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found && src != staged_src) {
                        is_ok = false;
                        // GGML_CUDA_FUSION_RANGE_TRACE: print each fusion this check rejects (they depend on the
                        // allocation, so a graph change elsewhere can move them); a topk-moe that then runs on
                        // staged logits is printed too
                        static const bool trace = getenv("GGML_CUDA_FUSION_RANGE_TRACE") != nullptr;
                        if (trace) {
                            fprintf(stderr, "fusion range reject: start %d %s (%s) dst %s src %s (%s)\n", node_idx,
                                    ggml_op_desc(cgraph->nodes[node_idx]), cgraph->nodes[node_idx]->name, dst->name,
                                    src->name, ggml_op_desc(src));
                        }
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            static const bool allow_input_alias = getenv("GGML_CUDA_MMVQ_INPUT_ALIAS") != nullptr &&
                    std::atoi(getenv("GGML_CUDA_MMVQ_INPUT_ALIAS"));
            // Quantized MMVQ stages the complete F32 input before writing its output on the same stream.
            const ggml_tensor * staged_src = allow_input_alias && is_equal(mul_mat_glu_ops, ops) &&
                    ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up) ? ffn_up->src[1] : nullptr;
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false, staged_src);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ssm_conv->src[2] != nullptr) {
            return false;
        }
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

struct ggml_cuda_moe_combine_args {
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * weights = nullptr;
    ggml_tensor * dst = nullptr;
    // GGML_CUDA_MOE_COMBINE_ADD: experts + experts_b in front of the weights, + post behind the sum
    const ggml_tensor * experts_b = nullptr;
    const ggml_tensor * post = nullptr;
};

static int ggml_cuda_moe_combine_fusion(
        ggml_cgraph * cgraph, int node_idx, ggml_cuda_moe_combine_args & args) {
    static const bool enabled = getenv("GGML_CUDA_MOE_COMBINE_FUSION") != nullptr &&
            std::atoi(getenv("GGML_CUDA_MOE_COMBINE_FUSION"));
    if (!enabled || node_idx >= cgraph->n_nodes) {
        return 0;
    }

    ggml_tensor * weighted = cgraph->nodes[node_idx];
    static constexpr char prefix[] = "ffn_moe_weighted-";
    if (weighted->op != GGML_OP_MUL || strncmp(weighted->name, prefix, sizeof(prefix) - 1) != 0 ||
            weighted->type != GGML_TYPE_F32 || weighted->ne[1] < 2 || weighted->ne[1] > 32 ||
            weighted->ne[2] < 1 || weighted->ne[3] != 1) {
        return 0;
    }

    const int n_experts = weighted->ne[1];
    const int n_ops = 2*n_experts;
    if (node_idx + n_ops > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * experts = weighted->src[0];
    const ggml_tensor * weights = weighted->src[1];
    if (!experts || !weights || experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(experts, weighted) || experts->nb[0] != sizeof(float) ||
            weights->ne[0] != 1 || weights->ne[1] != n_experts ||
            weights->ne[2] != weighted->ne[2] || weights->ne[3] != 1 ||
            weights->nb[0] != sizeof(float)) {
        return 0;
    }

    std::vector<ggml_op> ops;
    ops.reserve(n_ops);
    ops.push_back(GGML_OP_MUL);
    std::vector<ggml_tensor *> views;
    views.reserve(n_experts);
    for (int expert = 0; expert < n_experts; ++expert) {
        ggml_tensor * view = cgraph->nodes[node_idx + 1 + expert];
        if (view->op != GGML_OP_VIEW || view->src[0] != weighted || view->type != GGML_TYPE_F32 ||
                view->ne[0] != weighted->ne[0] || view->ne[1] != weighted->ne[2] ||
                view->ne[2] != 1 || view->ne[3] != 1 || view->nb[0] != sizeof(float)) {
            return 0;
        }
        views.push_back(view);
        ops.push_back(GGML_OP_VIEW);
    }

    ggml_tensor * previous = views[0];
    for (int expert = 1; expert < n_experts; ++expert) {
        ggml_tensor * add = cgraph->nodes[node_idx + n_experts + expert];
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 ||
                !((add->src[0] == previous && add->src[1] == views[expert]) ||
                  (add->src[1] == previous && add->src[0] == views[expert])) ||
                add->ne[0] != weighted->ne[0] || add->ne[1] != weighted->ne[2] ||
                add->ne[2] != 1 || add->ne[3] != 1 || add->nb[0] != sizeof(float)) {
            return 0;
        }
        previous = add;
        ops.push_back(GGML_OP_ADD);
    }

    const int output_node = node_idx + n_ops - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, n_ops, ops.data(), &output_node, 1) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, n_ops, &output_node, 1)) {
        return 0;
    }

    args.experts = experts;
    args.weights = weights;
    args.dst = previous;
    return n_ops - 1;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

static int32_t ggml_cuda_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

static bool ggml_cuda_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    const char * pa = (const char *) a;
    const char * pb = (const char *) b;
    return pa < pb + nb && pb < pa + na;
}

// GGML_CUDA_MOE_COMBINE_ADD=1 (default 0, needs GGML_CUDA_MOE_COMBINE_FUSION): add(hot, cold) in front of the weighted
// combine and add(sum, shared expert) behind it run in the same kernel. Bit-identical.
static int ggml_cuda_moe_combine_add_fusion(ggml_cgraph * cgraph, int i, ggml_cuda_moe_combine_args & args) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_MOE_COMBINE_ADD");
    if (!enabled || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * add = cgraph->nodes[i];
    if (add->op != GGML_OP_ADD || cgraph->nodes[i + 1]->op != GGML_OP_MUL || cgraph->nodes[i + 1]->src[0] != add ||
            add->type != GGML_TYPE_F32 || add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add->src[0], add) || !ggml_are_same_shape(add->src[1], add) ||
            !ggml_are_same_stride(add->src[0], add) || !ggml_are_same_stride(add->src[1], add)) {
        return 0;
    }
    const int skip = ggml_cuda_moe_combine_fusion(cgraph, i + 1, args);
    if (skip == 0) {
        return 0;
    }
    int n = skip + 2; // the add, the combine
    std::vector<ggml_op> ops;
    for (int j = i; j < i + n; ++j) {
        ops.push_back(cgraph->nodes[j]->op);
    }
    args.experts   = add->src[0];
    args.experts_b = add->src[1];
    if (i + n < cgraph->n_nodes) {
        ggml_tensor * post = cgraph->nodes[i + n];
        const int out = i + n;
        ops.push_back(post->op);
        if (post->op == GGML_OP_ADD && post->src[0] == args.dst && post->type == GGML_TYPE_F32 && post->src[1]->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(post, args.dst) && ggml_are_same_shape(post->src[1], post) &&
                post->nb[0] == sizeof(float) && post->src[1]->nb[0] == sizeof(float) &&
                ggml_can_fuse_subgraph(cgraph, i, n + 1, ops.data(), &out, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, n + 1, &out, 1)) {
            args.post = post->src[1];
            args.dst  = post;
            return n;
        }
        ops.pop_back();
    }
    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops.data(), &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }
    return n - 1;
}

// GGML_CUDA_HC_FUSION=1 (default 0): the small nodes around the hyper-connection matvecs of a decode batch.
// scale -> view(leading columns) -> silu, with the q8_1 copy for the matvec that reads it, and
// sigmoid -> scale -> dsv4_hc_post. Bit-identical.
static int ggml_cuda_hc_fusion(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_HC_FUSION");
    ggml_tensor * node = cgraph->nodes[i];
    if (!enabled || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * n1 = cgraph->nodes[i + 1];
    ggml_tensor * n2 = cgraph->nodes[i + 2];
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && n1->op == GGML_OP_SCALE &&
            n2->op == GGML_OP_DSV4_HC_POST && n1->src[0] == node && n2->src[2] == n1 && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[0]->nb[0] == sizeof(float) && ggml_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE }) &&
            ggml_cuda_graph_use_count(cgraph, n1) == 1 && !(n1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        const int out = i + 2;
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out, 1)) {
            ggml_cuda_op_dsv4_hc_post(*cuda_ctx, n2, n1);
            return 2;
        }
        return 0;
    }
    if (node->op != GGML_OP_SCALE || n1->op != GGML_OP_VIEW || n2->op != GGML_OP_UNARY || ggml_get_unary_op(n2) != GGML_UNARY_OP_SILU ||
            n1->view_src == nullptr || n1->data != node->data || n1->src[0] != node || n2->src[0] != n1) {
        return 0;
    }
    const ggml_tensor * src = node->src[0];
    // every output is written, so other users of the scaled tensor do not matter
    if (src->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 || n2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
            !ggml_is_contiguous(node) || !ggml_is_contiguous(n2) || node->ne[2] != 1 || node->ne[3] != 1 || node->ne[1] > MMVQ_MAX_BATCH_SIZE ||
            n1->ne[0] % 256 != 0 || n1->ne[1] != node->ne[1] || n1->nb[1] != node->nb[1] ||
            (node->data != src->data && ggml_cuda_ranges_overlap(node->data, ggml_nbytes(node), src->data, ggml_nbytes(src))) ||
            ggml_cuda_ranges_overlap(n2->data, ggml_nbytes(n2), src->data, ggml_nbytes(src)) ||
            ggml_cuda_ranges_overlap(n2->data, ggml_nbytes(n2), node->data, ggml_nbytes(node))) {
        return 0;
    }
    void * q8_1 = nullptr;
    ggml_cuda_graph_fusion * gfu = cuda_ctx->graph_fusion;
    if (gfu != nullptr && gfu->q8_1_active && cuda_ctx->curr_stream_no == 0) {
        for (int j = i + 3; j < std::min(i + 7, cgraph->n_nodes); ++j) {
            const ggml_tensor * user = cgraph->nodes[j];
            if (user->op == GGML_OP_MUL_MAT && user->src[1] == n2 && ggml_is_quantized(user->src[0]->type) &&
                    ggml_cuda_should_fuse_mul_mat_vec_q(user)) {
                const int64_t key[8] = { (int64_t) (uintptr_t) n2->data, n2->ne[0], n2->ne[1], n2->ne[2], n2->ne[3],
                    (int64_t) (n2->nb[1]/sizeof(float)), (int64_t) (n2->nb[2]/sizeof(float)), (int64_t) (n2->nb[3]/sizeof(float)) };
                ggml_cuda_q8_1_slot & slot = gfu->q8_1_claim(key, (const char *) n2->data, (const char *) n2->data + ggml_nbytes(n2));
                slot.fresh = true;
                q8_1 = slot.buf;
                break;
            }
        }
    }
    ggml_cuda_op_scale_silu(*cuda_ctx, node, n2, q8_1);
    return 2;
}

// GGML_CUDA_TOPK_MOE_STAGE: 1 (default) lets a topk-moe fusion run when its outputs overlap the router logits.
// The allocator hands the logits' memory to the weights or ids once the gating activation has read them; with more
// than one row a row's outputs can land in a row another block still reads, so the memory check rejects the fusion
// and the layer runs unfused - in as many layers as the layout happens to give (Qwen4 30k verify: varied with any
// graph change). Staging copies the logits to a pool buffer the fused kernel reads instead. 0 keeps the rejection.
static bool ggml_cuda_topk_moe_stage_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_TOPK_MOE_STAGE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

// the memory check of a topk-moe fusion; on a clash with the logits only, copy them to buf and point *src at the copy
static bool ggml_cuda_topk_moe_check_ranges(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx,
                                            int n_ops, const int * out_nodes, const ggml_tensor * logits,
                                            ggml_cuda_pool_alloc<char> & buf, ggml_tensor & staged, const ggml_tensor ** src) {
    *src = logits;
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, n_ops, out_nodes, 2, /*is_topk_moe=*/true)) {
        return true;
    }
    if (!ggml_cuda_topk_moe_stage_enabled() || !ggml_is_contiguous(logits) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, n_ops, out_nodes, 2, /*is_topk_moe=*/true, logits)) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(logits);
    buf.alloc(nbytes);
    CUDA_CHECK(cudaMemcpyAsync(buf.get(), logits->data, nbytes, cudaMemcpyDeviceToDevice, ctx.stream()));
    staged      = *logits;
    staged.data = buf.get();
    *src        = &staged;
    static std::atomic<bool> logged{false};
    if (getenv("GGML_CUDA_TOPK_MOE_TRACE") && !logged.exchange(true)) {
        fprintf(stderr, "ggml_cuda: topk-moe fusion reads staged logits (outputs overlap them, %lld rows)\n",
                (long long) ggml_nrows(logits));
    }
    return true;
}

// try and fuse nodes and return the number of nodes to skip
static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // GGML_CUDA_L2_CLIP_FUSION: [mul(x, w)] -> l2_norm -> scale (Inkling clip() of q, k and the relative logits)
    static const bool l2_clip = getenv("GGML_CUDA_L2_CLIP_FUSION") != nullptr && atoi(getenv("GGML_CUDA_L2_CLIP_FUSION")) != 0;
    if (l2_clip && (node->op == GGML_OP_MUL || node->op == GGML_OP_L2_NORM)) {
        const bool has_mul = node->op == GGML_OP_MUL;
        const int  n       = has_mul ? 3 : 2;
        if (i + n - 1 < cgraph->n_nodes) {
            const ggml_tensor * mul = has_mul ? node : nullptr;
            const ggml_tensor * l2  = cgraph->nodes[i + n - 2];
            ggml_tensor *       sc  = cgraph->nodes[i + n - 1];
            const ggml_tensor * src = has_mul ? mul->src[0] : l2->src[0];
            const ggml_tensor * w   = has_mul ? mul->src[1] : nullptr;
            const enum ggml_op ops_mul[3] = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE };
            const enum ggml_op ops_l2[2]  = { GGML_OP_L2_NORM, GGML_OP_SCALE };
            const int out[1] = { i + n - 1 };
            bool ok = l2->op == GGML_OP_L2_NORM && sc->op == GGML_OP_SCALE && sc->src[0] == l2 && (!has_mul || l2->src[0] == mul) &&
                      src->type == GGML_TYPE_F32 && l2->type == GGML_TYPE_F32 && sc->type == GGML_TYPE_F32 &&
                      src->nb[0] == sizeof(float) && ggml_are_same_shape(src, l2) && ggml_are_same_shape(l2, sc) &&
                      ggml_is_contiguous(l2) && ggml_is_contiguous(sc) && l2->ne[0] < 1024 &&
                      ggml_can_fuse_subgraph(cgraph, i, n, has_mul ? ops_mul : ops_l2, out, 1);
            if (ok && has_mul) {
                ok = w->type == GGML_TYPE_F32 && w->nb[0] == sizeof(float) && ggml_are_same_shape(src, mul) &&
                     ggml_can_repeat(w, src) && w->ne[3] == 1 && src->ne[3] == 1;
            }
            if (ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, out, 1)) {
                ggml_cuda_op_l2_norm_clip(*cuda_ctx, mul, l2, sc);
                return n - 1;
            }
        }
    }

    // depth attention residuals and loop gates (Inkling 2), see attn-res.cuh
    if (node->op == GGML_OP_RMS_NORM) {
        const int n_skip = ggml_cuda_try_attn_res_fusion(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    } else if (node->op == GGML_OP_CONCAT) {
        const int n_skip = ggml_cuda_try_loop_gate_fusion(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    const int hc_skip = ggml_cuda_hc_fusion(cuda_ctx, cgraph, i);
    if (hc_skip > 0) {
        return hc_skip;
    }

    ggml_cuda_moe_combine_args moe_combine;
    int moe_combine_skip = ggml_cuda_moe_combine_add_fusion(cgraph, i, moe_combine);
    if (moe_combine_skip == 0) {
        moe_combine = {};
        moe_combine_skip = ggml_cuda_moe_combine_fusion(cgraph, i, moe_combine);
    }
    if (moe_combine_skip > 0) {
        static std::atomic<bool> logged{false};
        if (getenv("GGML_CUDA_MOE_COMBINE_TRACE") && !logged.exchange(true)) {
            fprintf(stderr, "ggml_cuda: MoE weighted combine fusion active: experts=%lld tokens=%lld skipped_nodes=%d\n",
                    (long long) moe_combine.experts->ne[1],
                    (long long) moe_combine.experts->ne[2], moe_combine_skip);
        }
        ggml_cuda_op_moe_combine(*cuda_ctx, moe_combine.experts, moe_combine.weights, moe_combine.dst, moe_combine.experts_b, moe_combine.post);
        return moe_combine_skip;
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // grouped topk-moe (BAILINGMOE3 / Ling): SIGMOID + group mask + TOP_K, before flat ARGSORT path
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        ggml_cuda_topk_moe_grouped_args  gargs;
        ggml_cuda_topk_moe_grouped_match match;
        if (ggml_cuda_topk_moe_grouped_match_nodes(cgraph, i, gargs, match)) {
            std::vector<ggml_op> ops(match.n_nodes);
            for (int j = 0; j < match.n_nodes; ++j) {
                ops[j] = cgraph->nodes[i + j]->op;
            }
            int out_nodes[2] = { match.ids_idx, match.weights_idx };
            ggml_cuda_pool_alloc<char> staged_buf(cuda_ctx->pool());
            ggml_tensor                staged_logits;
            const ggml_tensor *        logits_src = match.logits;
            if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                    ggml_cuda_topk_moe_check_ranges(*cuda_ctx, cgraph, i, (int) ops.size(), out_nodes, match.logits,
                                                    staged_buf, staged_logits, &logits_src)) {
                gargs.weight_eps = ggml_cuda_moe_weight_eps();
                static std::atomic<bool> logged{false};
                if (getenv("GGML_CUDA_TOPK_MOE_TRACE") && !logged.exchange(true)) {
                    fprintf(stderr, "ggml_cuda: grouped topk-moe fusion active: experts=128 groups=8 used=4 top=8 tokens=%d nodes=%d bias=%d norm=%d scale=%d\n",
                            (int) match.logits->ne[1], match.n_nodes,
                            (int) gargs.prob_bias, (int) gargs.norm, (int) gargs.scale);
                }
                ggml_cuda_op_topk_moe_grouped(*cuda_ctx, logits_src, match.weights, match.ids,
                                              match.clamp, match.scale, match.bias, gargs);
                return match.n_nodes - 1;
            }
            static std::atomic<bool> fuse_fail_logged{false};
            if (getenv("GGML_CUDA_TOPK_MOE_TRACE") && !fuse_fail_logged.exchange(true)) {
                fprintf(stderr, "ggml_cuda: grouped topk-moe matcher hit but subgraph fuse failed (nodes=%d ids_idx=%d weights_idx=%d)\n",
                        match.n_nodes, match.ids_idx, match.weights_idx);
            }
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_cuda_pool_alloc<char> staged_buf(cuda_ctx->pool());
            ggml_tensor                staged_logits;
            const ggml_tensor *        logits_src = logits;
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_topk_moe_check_ranges(*cuda_ctx, cgraph, i, (int) ops.size(), out_nodes, logits,
                                                        staged_buf, staged_logits, &logits_src)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits_src, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_topk_moe_check_ranges(*cuda_ctx, cgraph, i, (int) ops.size(), out_nodes, logits,
                                                        staged_buf, staged_logits, &logits_src)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits_src, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.skip_slot  = ggml_cuda_mul_mat_id_skip_slot(up_n);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.skip_slot  = ggml_cuda_mul_mat_id_skip_slot(up_n);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.skip_slot  = ggml_cuda_mul_mat_id_skip_slot(up_n);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);
                fusion_data.skip_slot  = ggml_cuda_mul_mat_id_skip_slot(up);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, true)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate   = gate->src[0];
                fusion_data.glu_op = ggml_get_glu_op(glu);
                fusion_data.skip_slot  = ggml_cuda_mul_mat_id_skip_slot(up);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;
            fusion_data.skip_slot = ggml_cuda_mul_mat_id_skip_slot(mm_node);

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;
        fusion_data.skip_slot = ggml_cuda_mul_mat_id_skip_slot(mm_node);

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

// true if a node in (i0, i1), other than the ignored ones, writes [lo, lo + n) or, with reads, reads it.
// skip: plan marks by node index; nodes marked 1 never run and nothing else produces their output.
static bool ggml_cuda_graph_range_touched(const ggml_cgraph * cgraph, int i0, int i1, const void * lo, size_t n, bool reads,
                                          const std::vector<const ggml_tensor *> & ignore,
                                          const std::vector<char> * skip = nullptr) {
    for (int j = i0 + 1; j < i1; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node) || std::find(ignore.begin(), ignore.end(), node) != ignore.end() ||
                (skip != nullptr && (*skip)[j] == 1)) {
            continue;
        }
        if (node->data != nullptr && ggml_cuda_ranges_overlap(node->data, ggml_nbytes(node), lo, n)) {
            return true;
        }
        if (!reads) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src != nullptr && src->data != nullptr && ggml_cuda_ranges_overlap(src->data, ggml_nbytes(src), lo, n)) {
                return true;
            }
        }
    }
    return false;
}

// nodes between the projections of one token and the gated_delta_net of a delta product layer, see ggml_cuda_gdn_step
struct ggml_cuda_gdn_step_match {
    const ggml_tensor * q      = nullptr;
    const ggml_tensor * k      = nullptr;
    const ggml_tensor * v      = nullptr;
    const ggml_tensor * beta   = nullptr;
    const ggml_tensor * g      = nullptr;
    const ggml_tensor * g_bias = nullptr;
    const ggml_tensor * g_a    = nullptr;
    const ggml_tensor * q_norm = nullptr;
    const ggml_tensor * k_norm = nullptr;
    float q_scale = 1.0f;
    float k_scale = 1.0f;
    std::vector<const ggml_tensor *> folded; // these nodes need not run
};

static bool ggml_cuda_single_use_f32(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_cuda_graph_use_count(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
}

static const ggml_tensor * ggml_cuda_strip_reshape(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE && ggml_cuda_single_use_f32(cgraph, t)) {
        t = t->src[0];
    }
    return t;
}

// Works before the memory plan too: looks at nodes and shapes only.
static bool ggml_cuda_match_gdn_step(const ggml_cgraph * cgraph, const ggml_tensor * gdn, ggml_cuda_gdn_step_match & m) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] != nullptr || gdn->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t S_k   = gdn->src[0]->ne[0];
    const int64_t H_k   = gdn->src[0]->ne[1];
    const int64_t S_v   = gdn->src[2]->ne[0];
    const int64_t H     = gdn->src[2]->ne[1];
    const int64_t steps = gdn->src[2]->ne[2];
    if (steps < 2 || steps > 16 || gdn->src[2]->ne[3] != 1 || (S_k != 64 && S_k != 128) || S_v % 16 != 0 || H % H_k != 0 ||
            ggml_get_op_params_i32(gdn, 0) != 1 || ggml_get_op_params_i32(gdn, 1) != steps || gdn->src[3]->ne[0] != 1) {
        return false;
    }

    // node of this op with one user, behind reshapes
    const auto take = [&](const ggml_tensor * t, ggml_op op) -> const ggml_tensor * {
        t = ggml_cuda_strip_reshape(cgraph, t);
        if (t->op != op || !ggml_cuda_single_use_f32(cgraph, t)) {
            return nullptr;
        }
        m.folded.push_back(t);
        return t;
    };
    const auto take_unary = [&](const ggml_tensor * t, ggml_unary_op op) {
        const ggml_tensor * u = take(t, GGML_OP_UNARY);
        return u != nullptr && ggml_get_unary_op(u) == op ? u : nullptr;
    };
    const auto raw = [](const ggml_tensor * t, int64_t n) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    };
    // pad that puts steps - 1 zero steps in front of (front) or behind the n values of one step
    const auto take_pad = [&](const ggml_tensor * t, int64_t n, bool front) -> const ggml_tensor * {
        const ggml_tensor * pad = take(t, GGML_OP_PAD);
        if (pad == nullptr || ggml_nelements(pad->src[0]) != n || ggml_get_op_params_i32(pad, 8) != 0) {
            return nullptr;
        }
        int dim = -1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            const int l = ggml_get_op_params_i32(pad, 2*d + 0);
            const int r = ggml_get_op_params_i32(pad, 2*d + 1);
            if (l == 0 && r == 0) {
                continue;
            }
            if (dim >= 0 || l != (front ? steps - 1 : 0) || r != (front ? 0 : steps - 1)) {
                return nullptr;
            }
            dim = d;
        }
        for (int d = std::max(dim, 0); d < GGML_MAX_DIMS; ++d) {
            if (pad->src[0]->ne[d] != 1) {
                return nullptr;
            }
        }
        return dim < 0 ? nullptr : pad->src[0];
    };
    // rms_norm(x) * factor
    const auto take_norm = [&](const ggml_tensor * t, const ggml_tensor *& norm, float & factor) -> const ggml_tensor * {
        const ggml_tensor * sc = take(t, GGML_OP_SCALE);
        if (sc == nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f) {
            return nullptr;
        }
        factor = ggml_get_op_params_f32(sc, 0);
        norm   = take(sc->src[0], GGML_OP_RMS_NORM);
        return norm != nullptr && norm->ne[0] == S_k ? norm->src[0] : nullptr;
    };

    const ggml_tensor * q = take_pad(gdn->src[0], S_k*H_k, true);
    m.q = q != nullptr ? take_norm(q, m.q_norm, m.q_scale) : nullptr;
    m.k = take_norm(gdn->src[1], m.k_norm, m.k_scale);
    if (m.q == nullptr || m.k == nullptr || !raw(m.q, S_k*H_k) || !raw(m.k, S_k*H_k*steps)) {
        return false;
    }

    const ggml_tensor * cont = take(gdn->src[2], GGML_OP_CONT);
    const ggml_tensor * sig  = take_unary(gdn->src[4], GGML_UNARY_OP_SIGMOID);
    if (cont == nullptr || sig == nullptr || !raw(cont->src[0], S_v*H*steps) || !raw(sig->src[0], H*steps)) {
        return false;
    }
    m.v    = cont->src[0];
    m.beta = sig->src[0];

    const ggml_tensor * g   = take_pad(gdn->src[3], H, false);
    const ggml_tensor * mul = g != nullptr ? take(g, GGML_OP_MUL) : nullptr;
    const ggml_tensor * sp  = mul != nullptr ? take_unary(mul->src[0], GGML_UNARY_OP_SOFTPLUS) : nullptr;
    const ggml_tensor * add = sp != nullptr ? take(sp->src[0], GGML_OP_ADD) : nullptr;
    if (add == nullptr || !raw(add, H) || !raw(add->src[0], H) || !raw(add->src[1], H) || !raw(mul->src[1], H)) {
        return false;
    }
    m.g      = add->src[0];
    m.g_bias = add->src[1];
    m.g_a    = mul->src[1];
    return true;
}

// mul(x or cont(x), silu(gate)) -> rms_norm of rows -> mul(., w), see ggml_cuda_norm_gated
struct ggml_cuda_norm_gated_match {
    const ggml_tensor * x    = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * w    = nullptr;
    int                 out  = -1; // index of the last mul
    std::vector<const ggml_tensor *> folded; // the nodes in front of the norm
};

static bool ggml_cuda_match_norm_gated(const ggml_cgraph * cgraph, int i, ggml_cuda_norm_gated_match & m) {
    const ggml_tensor * norm = cgraph->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || !ggml_cuda_single_use_f32(cgraph, norm) || !ggml_is_contiguous(norm->src[0])) {
        return false;
    }
    const int64_t n   = ggml_nelements(norm);
    const auto    raw = [n](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    };
    const ggml_tensor * mul = ggml_cuda_strip_reshape(cgraph, norm->src[0]);
    if (mul->op != GGML_OP_MUL || !ggml_cuda_single_use_f32(cgraph, mul) || !raw(mul->src[0]) || !raw(mul->src[1])) {
        return false;
    }
    for (int s = 0; s < 2 && m.gate == nullptr; ++s) {
        const ggml_tensor * silu = mul->src[s];
        if (silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && ggml_cuda_single_use_f32(cgraph, silu) && raw(silu->src[0])) {
            m.gate = silu->src[0];
            m.x    = mul->src[1 - s];
            m.folded.push_back(silu);
        }
    }
    if (m.gate == nullptr) {
        return false;
    }
    m.folded.push_back(mul);
    if (m.x->op == GGML_OP_CONT && ggml_cuda_single_use_f32(cgraph, m.x) && raw(m.x->src[0])) {
        m.folded.push_back(m.x);
        m.x = m.x->src[0];
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == cgraph->nodes[j - 1] &&
            ggml_cuda_single_use_f32(cgraph, cgraph->nodes[j])) {
        j++;
    }
    const ggml_tensor * out = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    if (out == nullptr || out->op != GGML_OP_MUL || out->src[0] != cgraph->nodes[j - 1] || out->src[1] == out->src[0] || !raw(out) || !raw(out->src[1])) {
        return false;
    }
    m.w   = out->src[1];
    m.out = j;
    return true;
}

// Plan the non-adjacent fusions of one graph evaluation (see graph-fusion.cuh). Every pattern requires that
// all uses of a skipped tensor are inside this graph and that moving the work does not reorder memory accesses.
static void ggml_cuda_graph_fusion_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, bool concurrent) {
    static const bool conv_on  = ggml_cuda_env_flag("GGML_CUDA_CONV_CONCAT_FUSION");
    // conv -> add(x, conv) -> scale inside the fused conv (needs CONV_CONCAT_FUSION)
    static const bool res_on   = conv_on && ggml_cuda_env_flag("GGML_CUDA_CONV_RESIDUAL_FUSION");
    // and the layer residual add(y, .) that follows the scale
    static const bool post_add_on = res_on && ggml_cuda_env_flag("GGML_CUDA_CONV_RESIDUAL_ADD");
    static const bool state_on = ggml_cuda_env_flag("GGML_CUDA_GDN_STATE_INPLACE");
    static const bool l2_on    = ggml_cuda_env_flag("GGML_CUDA_GDN_L2_FUSION");
    static const bool gate_on  = ggml_cuda_env_flag("GGML_CUDA_GDN_GATE_FUSION");
    static const bool q8_1_on  = ggml_cuda_env_flag("GGML_CUDA_Q8_1_REUSE");
    static const bool no_fuse  = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    // matvec epilogues (ggml_cuda_mm_epilogue)
    static const bool epi_conv_on   = conv_on && ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_CONV");
    static const bool epi_gate_on   = ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_GATE");
    static const bool epi_weight_on = ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_WEIGHT");
    static const bool epi_sum_on    = ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_BIAS") && ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_BIAS_SUM");
    static const bool conv_state_on = epi_conv_on && ggml_cuda_env_flag("GGML_CUDA_CONV_STATE_INPLACE");
    // work folded into the rms_norm of one row (ggml_cuda_norm_row)
    static const bool norm_q8_1_on  = q8_1_on && ggml_cuda_env_flag("GGML_CUDA_NORM_Q8_1");
    // GGML_CUDA_NORM_Q8_1_ROWS (default 1): up to this many rows, whose reshape the matvec may read
    static const int  norm_rows_max = getenv("GGML_CUDA_NORM_Q8_1_ROWS") ? std::max(1, atoi(getenv("GGML_CUDA_NORM_Q8_1_ROWS"))) : 1;
    static const bool norm_add_on   = ggml_cuda_env_flag("GGML_CUDA_NORM_ADD_FUSION");
    // cont of an already contiguous result: the kernel that produces it writes the copy
    static const bool cont_on       = ggml_cuda_env_flag("GGML_CUDA_CONT_FUSION");
    // delta product layers and gated layers with low-rank adapters (Dory 2.0)
    static const bool step_on       = ggml_cuda_env_flag("GGML_CUDA_GDN_STEP_FUSION");
    static const bool norm_gate_on  = ggml_cuda_env_flag("GGML_CUDA_NORM_GATE_FUSION");
    static const bool norm_shift_on = norm_q8_1_on && ggml_cuda_env_flag("GGML_CUDA_NORM_SHIFT_FUSION");
    static const bool epi_scale_on  = ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_SCALE_ADD");
    static const bool epi_relu_on   = ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_RELU_SQR");
    static const bool narrow_on     = ggml_cuda_env_flag("GGML_CUDA_MMVQ_NARROW");
    static const bool input_alias   = ggml_cuda_env_flag("GGML_CUDA_MMVQ_INPUT_ALIAS");
    static const bool plan_on       = conv_on || state_on || l2_on || gate_on || epi_gate_on || epi_weight_on || epi_sum_on ||
                                      norm_q8_1_on || norm_add_on || cont_on || step_on || norm_gate_on || epi_scale_on ||
                                      epi_relu_on || narrow_on;

    if (!plan_on && !q8_1_on) {
        return;
    }
    if (cuda_ctx->graph_fusion == nullptr) {
        cuda_ctx->graph_fusion = new ggml_cuda_graph_fusion();
    }
    ggml_cuda_graph_fusion & gfu = *cuda_ctx->graph_fusion;
    gfu.skip_idx.clear();
    gfu.ran_idx.clear();
    gfu.n_skip = 0;
    gfu.conv.clear();
    gfu.n_conv_res = 0;
    gfu.gdn.clear();
    gfu.gdn_step.clear();
    gfu.norm_gated.clear();
    gfu.mm.clear();
    gfu.norm.clear();
    gfu.norm_src.clear();
    gfu.bias_sum.clear();
    gfu.q8_1_reset();
    gfu.q8_1_active = q8_1_on && !concurrent;
    static const int q8_1_slots = [] {
        const char * env = getenv("GGML_CUDA_Q8_1_REUSE_SLOTS");
        return env != nullptr ? std::max(1, std::min(atoi(env), GGML_CUDA_Q8_1_REUSE_MAX_SLOTS)) : 1;
    }();
    gfu.q8_1_n = q8_1_slots;

    if (concurrent || no_fuse || !plan_on) {
        return;
    }

    static const bool trace = ggml_cuda_env_flag("GGML_CUDA_GRAPH_FUSION_TRACE");
    const int64_t t_start = trace ? ggml_time_us() : 0;

    gfu.skip_idx.assign(cgraph->n_nodes, 0);
    gfu.ran_idx.assign(cgraph->n_nodes, 0);

    // uses of t (node index it) inside this graph; false if some use is elsewhere (another split) or t is an output.
    // The scan stops once the use count is reached; users follow their source closely in these patterns.
    auto local_users = [&](const ggml_tensor * t, int it, std::vector<int> & u) -> bool {
        u.clear();
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        const int32_t n_uses = ggml_cuda_graph_use_count(cgraph, t);
        for (int j = it + 1; j < cgraph->n_nodes && (int32_t) u.size() < n_uses; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cgraph->nodes[j]->src[s] == t) {
                    u.push_back(j);
                }
            }
        }
        return (int32_t) u.size() == n_uses;
    };
    auto find_before = [&](const ggml_tensor * t, int i) -> int {
        for (int j = i - 1; j >= 0; --j) {
            if (cgraph->nodes[j] == t) {
                return j;
            }
        }
        return -1;
    };
    auto single_use = [&](const ggml_tensor * t) {
        return ggml_cuda_graph_use_count(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && t->type == GGML_TYPE_F32;
    };
    // a matvec that takes ggml_cuda_mul_mat_vec_q with one column and can carry an epilogue
    auto epilogue_matvec = [&](const ggml_tensor * mm) {
        return (mm->op == GGML_OP_MUL_MAT || mm->op == GGML_OP_MUL_MAT_ID) && mm->type == GGML_TYPE_F32 &&
            mm->ne[mm->op == GGML_OP_MUL_MAT ? 1 : 2] == 1 && mm->ne[3] == 1 && mm->nb[0] == sizeof(float) &&
            (mm->op == GGML_OP_MUL_MAT_ID || mm->ne[2] == 1) && ggml_cuda_should_fuse_mul_mat_vec_q(mm) &&
            ggml_backend_cuda_get_device_count() == 1;
    };
    std::vector<int> users;
    std::vector<int> view_users;
    // true if a matvec on q8_1 data reads t; us: the users of t
    auto read_by_matvec = [&](const ggml_tensor * t, const std::vector<int> & us) {
        for (int j : us) {
            const ggml_tensor * user = cgraph->nodes[j];
            if ((user->op == GGML_OP_MUL_MAT || user->op == GGML_OP_MUL_MAT_ID) && user->src[1] == t &&
                    ggml_is_quantized(user->src[0]->type) && ggml_cuda_should_fuse_mul_mat_vec_q(user)) {
                return true;
            }
        }
        return false;
    };
    auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        return !ggml_cuda_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b));
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];

        // concat(conv_state, x) -> ssm_conv, cpy(view(concat) -> cache)
        if (conv_on && node->op == GGML_OP_CONCAT && ggml_get_op_params_i32(node, 0) == 0 && node->type == GGML_TYPE_F32 &&
                node->view_src == nullptr && node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                node->ne[3] == 1 && node->src[0]->ne[3] == 1 && node->src[1]->ne[3] == 1 &&
                node->src[0]->nb[0] % sizeof(float) == 0 && node->src[1]->nb[0] % sizeof(float) == 0) {
            const ggml_tensor * a = node->src[0];
            const ggml_tensor * b = node->src[1];
            const int64_t ne0_a = a->ne[0];
            const int64_t n_t   = b->ne[0];
            if (n_t > 32 || node->ne[1] % 128 != 0 || !local_users(node, i, users)) {
                continue;
            }
            int conv_idx = -1;
            std::vector<std::pair<int, int>> cpys; // {view idx, cpy idx}
            bool ok = true;
            for (int j : users) {
                const ggml_tensor * user = cgraph->nodes[j];
                if (user->op == GGML_OP_SSM_CONV && user->src[0] == node && user->src[1] != node && user->src[2] == nullptr &&
                        user->src[1]->ne[0] == ne0_a + 1 && conv_idx < 0) {
                    conv_idx = j;
                    continue;
                }
                if (user->op == GGML_OP_VIEW && user->view_src == node && user->src[0] == node) {
                    if (local_users(user, j, view_users) && view_users.size() == 1 &&
                            cgraph->nodes[view_users[0]]->op == GGML_OP_CPY && cgraph->nodes[view_users[0]]->src[0] == user) {
                        cpys.push_back({ j, view_users[0] });
                        continue;
                    }
                }
                ok = false;
                break;
            }
            if (!ok || conv_idx < 0 || (int) cpys.size() > GGML_CUDA_CONV_CONCAT_MAX_CPY) {
                continue;
            }

            ggml_cuda_ssm_conv_concat cc = {};
            cc.a     = (const char *) a->data;
            cc.a_nb0 = a->nb[0];
            cc.a_nb1 = a->nb[1];
            cc.a_nb2 = a->nb[2];
            cc.ne0_a = (int) ne0_a;
            cc.b     = (const char *) b->data;
            cc.b_nb0 = b->nb[0];
            cc.b_nb1 = b->nb[1];
            cc.b_nb2 = b->nb[2];
            std::vector<const ggml_tensor *> fused = { node, cgraph->nodes[conv_idx] };
            for (const auto & [view_idx, cpy_idx] : cpys) {
                const ggml_tensor * view = cgraph->nodes[view_idx];
                const ggml_tensor * cpy  = cgraph->nodes[cpy_idx];
                const ggml_tensor * dst  = cpy->src[1];
                fused.push_back(view);
                fused.push_back(cpy);
                // window [col, col + ne0_a) of every row, rows of one sequence contiguous in dst
                if (view->ne[0] != ne0_a || view->ne[1] != node->ne[1] || view->ne[2] != node->ne[2] ||
                        view->nb[0] != sizeof(float) || view->nb[1] != node->nb[1] || view->nb[2] != node->nb[2] ||
                        view->view_offs % sizeof(float) != 0 || view->view_offs / sizeof(float) + ne0_a > (size_t) node->ne[0] ||
                        dst->type != GGML_TYPE_F32 || dst->data == nullptr || dst->nb[0] != sizeof(float) || dst->ne[3] != 1 ||
                        (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    ok = false;
                    break;
                }
                int64_t seq_stride = -1;
                if (dst->ne[0] == ne0_a * node->ne[1] && dst->ne[1] == node->ne[2] && dst->ne[2] == 1) {
                    seq_stride = dst->nb[1];
                } else if (dst->ne[0] == ne0_a && dst->ne[1] == node->ne[1] && dst->ne[2] == node->ne[2] &&
                        dst->nb[1] == (size_t) ne0_a * sizeof(float)) {
                    seq_stride = dst->nb[2];
                }
                if (seq_stride < 0) {
                    ok = false;
                    break;
                }
                cc.cpy_col[cc.n_cpy]        = (int) (view->view_offs / sizeof(float));
                cc.cpy_dst[cc.n_cpy]        = (char *) dst->data;
                cc.cpy_seq_stride[cc.n_cpy] = seq_stride;
                cc.n_cpy++;
            }
            if (!ok) {
                continue;
            }
            // the sources must not change before the conv, the cache windows must not be touched between cpy and conv
            if (ggml_cuda_graph_range_touched(cgraph, i, conv_idx, a->data, ggml_nbytes(a), false, fused) ||
                    ggml_cuda_graph_range_touched(cgraph, i, conv_idx, b->data, ggml_nbytes(b), false, fused)) {
                continue;
            }
            // the conv output (or the bias add / silu fused into it) may alias the new tokens only element for element
            {
                const ggml_tensor * prev = cgraph->nodes[conv_idx];
                for (int j = conv_idx; j < std::min(conv_idx + 3, cgraph->n_nodes) && ok; ++j) {
                    const ggml_tensor * out = cgraph->nodes[j];
                    if (j > conv_idx && (out->src[0] != prev || (out->op != GGML_OP_ADD && out->op != GGML_OP_UNARY))) {
                        break;
                    }
                    prev = out;
                    const bool same_layout = out->data == b->data && out->nb[0] == b->nb[1] && out->nb[1] == b->nb[0] &&
                        (out->ne[2] == 1 || out->nb[2] == b->nb[2]) && out->ne[0] == b->ne[1] && out->ne[1] == b->ne[0];
                    if (ggml_cuda_ranges_overlap(out->data, ggml_nbytes(out), a->data, ggml_nbytes(a)) ||
                            (!same_layout && ggml_cuda_ranges_overlap(out->data, ggml_nbytes(out), b->data, ggml_nbytes(b)))) {
                        ok = false;
                    }
                }
            }
            if (!ok) {
                continue;
            }
            for (const auto & [view_idx, cpy_idx] : cpys) {
                const ggml_tensor * dst = cgraph->nodes[cpy_idx]->src[1];
                if (ggml_cuda_graph_range_touched(cgraph, std::min(cpy_idx, conv_idx), std::max(cpy_idx, conv_idx),
                                                  dst->data, ggml_nbytes(dst), true, fused)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }
            gfu.skip_idx[i] = 1;
            for (const auto & [view_idx, cpy_idx] : cpys) {
                gfu.skip_idx[cpy_idx] = 2; // the conv kernel writes this destination
            }
            gfu.n_skip += 1 + (int) cpys.size();

            // One token of one sequence whose only use is this conv: the matvec that computes it applies the conv
            // to each finished row (epilogue), nothing but views and the fused nodes lies between the two.
            const ggml_tensor * mm = b->view_src;
            const int im = epi_conv_on && mm != nullptr ? find_before(mm, i) : -1;
            // the conv may take the first rows of the matvec only, if every other user is a view of later rows
            bool part = im >= 0 && ggml_nelements(mm) > node->ne[1] && mm->type == GGML_TYPE_F32 && ggml_is_quantized(mm->src[0]->type) &&
                ggml_cuda_mmvq_more_epilogues(mm->src[0]->type) && local_users(mm, im, view_users);
            for (size_t u = 0; part && u < view_users.size(); ++u) {
                const ggml_tensor * view = cgraph->nodes[view_users[u]];
                bool to_conv = false;
                for (const ggml_tensor * t = b; t != nullptr && t != mm && !to_conv; t = t->src[0]) {
                    to_conv = t == view;
                }
                part = to_conv || (view->op == GGML_OP_VIEW && view->view_src == mm && view->view_offs >= (size_t) node->ne[1] * sizeof(float));
            }
            if (im >= 0 && n_t == 1 && ne0_a == 3 && node->ne[2] == 1 && cc.n_cpy <= 2 && cc.cpy_col[0] <= 1 &&
                    cc.cpy_col[1] <= 1 && cc.a_nb0 == sizeof(float) &&
                    cc.a_nb1 == 3 * sizeof(float) && cc.b_nb1 == sizeof(float) && b->data == mm->data &&
                    epilogue_matvec(mm) && mm->op == GGML_OP_MUL_MAT && (part || (ggml_nelements(mm) == node->ne[1] && single_use(mm)))) {
                const ggml_tensor * conv = cgraph->nodes[conv_idx];
                const ggml_tensor * cw   = conv->src[1];
                const bool silu = conv_idx + 1 < cgraph->n_nodes &&
                    ggml_cuda_can_fuse(cgraph, conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU });
                const int out_idx = conv_idx + (silu ? 1 : 0);
                ggml_tensor * out = cgraph->nodes[out_idx];
                bool chain = cw->type == GGML_TYPE_F32 && cw->data != nullptr && cw->nb[0] == sizeof(float) &&
                             cw->nb[1] == 4 * sizeof(float) && cw->ne[1] == node->ne[1] && out->type == GGML_TYPE_F32 &&
                             out->nb[0] == sizeof(float) && ggml_nelements(out) == node->ne[1] &&
                             // without the silu fusion a bias add or another consumer could follow the conv
                             (silu || !(out_idx + 1 < cgraph->n_nodes && cgraph->nodes[out_idx + 1]->op == GGML_OP_ADD &&
                                        cgraph->nodes[out_idx + 1]->src[0] == conv));
                for (const ggml_tensor * t = b; chain && t != mm; t = t->src[0]) {
                    chain = ggml_cuda_is_view_or_noop(t) && single_use(t) && t->src[0] != nullptr;
                }
                for (int j = im + 1; chain && j <= out_idx; ++j) {
                    const ggml_tensor * n = cgraph->nodes[j];
                    chain = ggml_cuda_is_view_or_noop(n) || gfu.skip_idx[j] != 0 || j == conv_idx || j == out_idx;
                }
                // the output must not land on anything the matvec still reads (it reads a q8_1 copy of its input)
                for (int s = 0; chain && s < (input_alias ? 1 : 2); ++s) {
                    chain = disjoint(out, mm->src[s]);
                }
                if (chain) {
                    ggml_cuda_mm_takeover & to = gfu.mm[mm];
                    if (part) {
                        to.dst      = const_cast<ggml_tensor *>(mm);
                        to.conv_out = out;
                        to.fusion.epi.conv_rows = node->ne[1];
                        to.fusion.epi.conv_out  = (float *) out->data;
                    } else {
                        to.dst = out;
                    }
                    to.fusion.epi.conv_w     = (const float *) cw->data;
                    to.fusion.epi.conv_state = (const float *) cc.a;
                    to.fusion.epi.conv_silu  = silu;
                    to.conv_a = a;
                    for (int k = 0; k < cc.n_cpy; ++k) {
                        to.fusion.epi.conv_dst[k]     = (float *) cc.cpy_dst[k];
                        to.fusion.epi.conv_dst_col[k] = cc.cpy_col[k];
                        to.conv_cpy[k]                = cgraph->nodes[cpys[k].second];
                    }
                    gfu.skip_idx[conv_idx] = 2;
                    gfu.skip_idx[out_idx]  = 2;
                    gfu.n_skip += 1 + (silu ? 1 : 0);
                    continue;
                }
            }
            // GGML_CUDA_CONV_RESIDUAL_FUSION: conv -> reshape -> add(x, .) -> scale (the Inkling short convolution with
            // its residual) in the same kernel: x is the new-token source b, the result goes to the scale node
            if (res_on && n_t <= 8 && node->ne[2] == 1) {
                const ggml_tensor * conv = cgraph->nodes[conv_idx];
                const ggml_tensor * cv   = conv;
                int j = conv_idx + 1;
                bool rok = single_use(cv) && !(conv->flags & GGML_TENSOR_FLAG_OUTPUT);
                while (rok && j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && cgraph->nodes[j]->src[0] == cv) {
                    cv  = cgraph->nodes[j];
                    rok = single_use(cv);
                    j++;
                }
                const ggml_tensor * add = rok && j + 1 < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
                const ggml_tensor * sc  = add ? cgraph->nodes[j + 1] : nullptr;
                const ggml_tensor * x   = nullptr;
                if (add && add->op == GGML_OP_ADD && sc->op == GGML_OP_SCALE && sc->src[0] == add && add->src[1] == cv &&
                        single_use(add) && gfu.skip_idx[j] == 0 && gfu.skip_idx[j + 1] == 0) {
                    x = add->src[0];
                }
                // x(channel c, token t) is b(t, c); the scale result is [channels, n_t] with contiguous rows
                if (x && x->type == GGML_TYPE_F32 && (const char *) x->data == cc.b && x->nb[0] == cc.b_nb1 &&
                        (n_t == 1 || x->nb[1] == cc.b_nb0) && x->ne[0] == node->ne[1] && x->ne[1] == n_t &&
                        ggml_are_same_shape(x, add) && ggml_are_same_shape(add, sc) && sc->type == GGML_TYPE_F32 &&
                        sc->nb[0] == sizeof(float) && sc->ne[0] == node->ne[1] && sc->ne[1] == n_t && sc->ne[2] == 1 &&
                        !(sc->flags & GGML_TENSOR_FLAG_OUTPUT) && !(add->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    // the result may replace the new tokens element for element, nothing else that the kernel reads or writes
                    const bool same_layout = (const char *) sc->data == cc.b && sc->nb[0] == x->nb[0] && (n_t == 1 || sc->nb[1] == x->nb[1]);
                    bool alias_ok = !ggml_cuda_ranges_overlap(sc->data, ggml_nbytes(sc), a->data, ggml_nbytes(a)) &&
                                    (same_layout || !ggml_cuda_ranges_overlap(sc->data, ggml_nbytes(sc), b->data, ggml_nbytes(b))) &&
                                    !ggml_cuda_ranges_overlap(sc->data, ggml_nbytes(sc), conv->src[1]->data, ggml_nbytes(conv->src[1]));
                    for (int k = 0; alias_ok && k < cc.n_cpy; ++k) {
                        const ggml_tensor * dst = cgraph->nodes[cpys[k].second]->src[1];
                        alias_ok = !ggml_cuda_ranges_overlap(sc->data, ggml_nbytes(sc), dst->data, ggml_nbytes(dst));
                    }
                    // a following add(y, result) of the same shape (the layer residual) goes into the kernel too
                    const ggml_tensor * post = nullptr;
                    const ggml_tensor * y    = nullptr;
                    if (alias_ok && j + 2 < cgraph->n_nodes && single_use(sc) && gfu.skip_idx[j + 2] == 0) {
                        const ggml_tensor * pa = cgraph->nodes[j + 2];
                        if (pa->op == GGML_OP_ADD && (pa->src[0] == sc || pa->src[1] == sc) && pa->src[0] != pa->src[1]) {
                            y = pa->src[0] == sc ? pa->src[1] : pa->src[0];
                            const bool shapes = y->type == GGML_TYPE_F32 && y->data != nullptr && y->nb[0] == sizeof(float) &&
                                ggml_are_same_shape(y, sc) && ggml_are_same_shape(pa, sc) && pa->type == GGML_TYPE_F32 &&
                                pa->nb[0] == sizeof(float) && !(pa->flags & GGML_TENSOR_FLAG_OUTPUT);
                            // the sum may replace y element for element; it must not touch what the kernel reads otherwise
                            const bool y_same = pa->data == y->data && (n_t == 1 || pa->nb[1] == y->nb[1]);
                            const bool pa_ok = shapes &&
                                (y_same || !ggml_cuda_ranges_overlap(pa->data, ggml_nbytes(pa), y->data, ggml_nbytes(y))) &&
                                !ggml_cuda_ranges_overlap(pa->data, ggml_nbytes(pa), a->data, ggml_nbytes(a)) &&
                                !ggml_cuda_ranges_overlap(pa->data, ggml_nbytes(pa), b->data, ggml_nbytes(b)) &&
                                !ggml_cuda_ranges_overlap(pa->data, ggml_nbytes(pa), conv->src[1]->data, ggml_nbytes(conv->src[1])) &&
                                !ggml_cuda_ranges_overlap(y->data, ggml_nbytes(y), a->data, ggml_nbytes(a));
                            bool cpy_ok = pa_ok;
                            for (int k = 0; cpy_ok && k < cc.n_cpy; ++k) {
                                const ggml_tensor * dst = cgraph->nodes[cpys[k].second]->src[1];
                                cpy_ok = !ggml_cuda_ranges_overlap(pa->data, ggml_nbytes(pa), dst->data, ggml_nbytes(dst)) &&
                                         !ggml_cuda_ranges_overlap(y->data, ggml_nbytes(y), dst->data, ggml_nbytes(dst));
                            }
                            if (cpy_ok && post_add_on) {
                                post = pa;
                            }
                        }
                    }
                    if (alias_ok) {
                        const ggml_tensor * fin = post ? post : sc;
                        cc.res_out     = (char *) fin->data;
                        cc.res_out_nb1 = fin->nb[1];
                        cc.res_out_nb2 = fin->nb[2];
                        if (post) {
                            cc.res_y     = (const char *) y->data;
                            cc.res_y_nb1 = y->nb[1];
                            gfu.skip_idx[j + 2] = 2;
                            gfu.n_skip++;
                        }
                        memcpy(&cc.res_scale, (const float *) sc->op_params + 0, sizeof(float));
                        memcpy(&cc.res_bias,  (const float *) sc->op_params + 1, sizeof(float));
                        gfu.skip_idx[j]     = 2;
                        gfu.skip_idx[j + 1] = 2;
                        gfu.n_skip += 2;
                        gfu.n_conv_res++;
                    }
                }
            }
            gfu.conv[cgraph->nodes[conv_idx]] = cc;
            continue;
        }

        // mul_mat_id(experts) -> mul(., weight per expert): the matvec scales the rows of each expert (one token)
        if (epi_weight_on && node->op == GGML_OP_MUL_MAT_ID && i + 1 < cgraph->n_nodes && epilogue_matvec(node)) {
            ggml_tensor *       mul = cgraph->nodes[i + 1];
            const ggml_tensor * wt  = mul->src[1];
            const int out_idx = i + 1;
            if (mul->op == GGML_OP_MUL && mul->src[0] == node && single_use(node) && ggml_are_same_shape(mul, node) &&
                    mul->type == GGML_TYPE_F32 && wt != nullptr && wt->type == GGML_TYPE_F32 && wt->data != nullptr &&
                    wt->ne[0] == 1 && wt->ne[1] == node->ne[1] && ggml_nelements(wt) == node->ne[1] && ggml_is_contiguous(wt) &&
                    ggml_is_contiguous(mul) && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out_idx, 1)) {
                ggml_cuda_mm_takeover & to = gfu.mm[node];
                to.dst = mul;
                to.fusion.skip_slot       = ggml_cuda_mul_mat_id_skip_slot(node);
                to.fusion.epi.chan_weight = (const float *) wt->data;
                gfu.skip_idx[out_idx] = 2;
                gfu.n_skip++;
            }
            continue;
        }

        // mul_mat + add(., bias) where the bias is the left-to-right sum of the 8 rows of one tensor (weighted MoE expert
        // outputs): the matvec adds up the rows itself, the add chain does not run. The rows must stay untouched up to
        // and by the matvec, whose output the allocator may have put on them.
        if (epi_sum_on && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_ADD &&
                epilogue_matvec(node)) {
            const ggml_tensor * add  = cgraph->nodes[i + 1];
            const ggml_tensor * bias = add->src[0] == node ? add->src[1] : add->src[1] == node ? add->src[0] : nullptr;
            const ggml_tensor * rows = nullptr;
            std::vector<const ggml_tensor *> chain;
            bool ok = bias != nullptr && ggml_are_same_shape(add->src[0], add->src[1]) &&
                      ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD });
            const ggml_tensor * t = bias;
            for (int k = 7; k >= 1 && ok; --k) {
                // t = add(previous, view of row k)
                ok = t->op == GGML_OP_ADD && single_use(t) && ggml_is_contiguous(t) && ggml_nelements(t) == node->ne[0];
                if (!ok) {
                    break;
                }
                const ggml_tensor * view = t->src[1];
                if (k == 7) {
                    rows = view->view_src;
                }
                ok = rows != nullptr && view->op == GGML_OP_VIEW && view->view_src == rows && single_use(view) &&
                     view->view_offs == (size_t) k * rows->nb[1] && ggml_nelements(view) == node->ne[0];
                chain.push_back(t);
                t = t->src[0];
            }
            // t is the view of row 0
            ok = ok && t->op == GGML_OP_VIEW && t->view_src == rows && t->view_offs == 0 && single_use(t) &&
                 rows->type == GGML_TYPE_F32 && rows->data != nullptr && ggml_is_contiguous(rows) && rows->ne[0] == node->ne[0] &&
                 rows->ne[1] == 8 && ggml_nelements(rows) == 8 * node->ne[0];
            const int i_first = ok ? find_before(chain.back(), i) : -1;
            if (ok && i_first >= 0 &&
                    !ggml_cuda_graph_range_touched(cgraph, i_first - 1, i + 2, rows->data, ggml_nbytes(rows), false, { node },
                                                   &gfu.skip_idx)) {
                std::vector<int> idx;
                for (const ggml_tensor * a : chain) {
                    idx.push_back(find_before(a, i));
                }
                if (std::find(idx.begin(), idx.end(), -1) == idx.end()) {
                    for (int j : idx) {
                        gfu.skip_idx[j] = 1;
                    }
                    gfu.n_skip += (int) idx.size();
                    gfu.bias_sum[bias] = { (const float *) rows->data, (int64_t) (rows->nb[1] / sizeof(float)) };
                    continue; // only the epilogue of mul_mat_vec_q knows that the sum does not exist
                }
            }
        }

        // mul_mat -> mul(., factors) [-> add(residual, .)], mul_mat -> relu -> sqr, and add(x, mul_mat) with short rows
        if ((epi_scale_on || epi_relu_on || narrow_on) && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && single_use(node) &&
                epilogue_matvec(node)) {
            ggml_tensor * n1 = cgraph->nodes[i + 1];
            ggml_tensor * n2 = i + 2 < cgraph->n_nodes ? cgraph->nodes[i + 2] : nullptr;
            const bool more  = ggml_cuda_mmvq_more_epilogues(node->src[0]->type);
            // contiguous operand of the same shape
            const auto operand = [&](const ggml_tensor * op, const ggml_tensor * known) -> const ggml_tensor * {
                const ggml_tensor * o = op->src[0] == known ? op->src[1] : op->src[1] == known ? op->src[0] : nullptr;
                return o != nullptr && o != known && o->type == GGML_TYPE_F32 && o->data != nullptr && ggml_is_contiguous(o) &&
                       ggml_nelements(o) == node->ne[0] && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                       ggml_nelements(op) == node->ne[0] ? o : nullptr;
            };
            // the matvec reads a q8_1 copy of its input, so the output may replace that
            const auto output_ok = [&](const ggml_tensor * out) {
                return disjoint(out, node->src[0]) && (input_alias || disjoint(out, node->src[1]));
            };
            const auto in_place_or_disjoint = [&](const ggml_tensor * out, const ggml_tensor * t) {
                return out->data == t->data || disjoint(out, t);
            };

            const ggml_tensor * factor = epi_scale_on && more && n1->op == GGML_OP_MUL ? operand(n1, node) : nullptr;
            if (factor != nullptr && disjoint(node, factor)) {
                const ggml_tensor * residual = n2 != nullptr && n2->op == GGML_OP_ADD && single_use(n1) ? operand(n2, n1) : nullptr;
                ggml_tensor * out = residual != nullptr && in_place_or_disjoint(n2, residual) && disjoint(n2, factor) && output_ok(n2) ? n2 : n1;
                if (out == n2 || (in_place_or_disjoint(n1, factor) && output_ok(n1))) {
                    ggml_cuda_mm_takeover & to = gfu.mm[node];
                    to.dst = out;
                    to.fusion.epi.out_scale = (const float *) factor->data;
                    to.fusion.epi.bias      = out == n2 ? (const float *) residual->data : nullptr;
                    gfu.skip_idx[i + 1] = out == n2 ? 1 : 2;
                    gfu.n_skip++;
                    if (out == n2) {
                        gfu.skip_idx[i + 2] = 2;
                        gfu.n_skip++;
                    }
                    continue;
                }
            }
            if (epi_relu_on && more && n2 != nullptr && ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU }) &&
                    n1->src[0] == node && single_use(n1) && ggml_nelements(n2) == node->ne[0] && n2->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(n2) && output_ok(n2)) {
                ggml_cuda_mm_takeover & to = gfu.mm[node];
                to.dst = n2;
                to.fusion.epi.relu_sqr = 1;
                gfu.skip_idx[i + 1] = 1;
                gfu.skip_idx[i + 2] = 2;
                gfu.n_skip += 2;
                continue;
            }
            const ggml_tensor * bias = narrow_on && n1->op == GGML_OP_ADD && ggml_cuda_can_mul_mat_vec_q_narrow(node) ? operand(n1, node) : nullptr;
            if (bias != nullptr && in_place_or_disjoint(n1, bias) && disjoint(n1, node->src[0]) && disjoint(n1, node->src[1])) {
                ggml_cuda_mm_takeover & to = gfu.mm[node];
                to.dst         = n1;
                to.narrow_bias = bias;
                if (gfu.q8_1_active && ggml_nelements(n1) % MATRIX_ROW_PADDING == 0) {
                    local_users(n1, i + 1, users);
                    if (read_by_matvec(n1, users)) {
                        to.q8_1 = n1;
                    }
                }
                gfu.skip_idx[i + 1] = 2;
                gfu.n_skip++;
                continue;
            }
        }

        // rms_norm(x * silu(gate)) * w: the norm multiplies and writes the q8_1 copy for the matvec behind it
        if (norm_gate_on && node->op == GGML_OP_RMS_NORM && gfu.norm_src.find(node) == gfu.norm_src.end()) {
            ggml_cuda_norm_gated_match m;
            const int64_t total = ggml_nelements(node);
            if (ggml_cuda_match_norm_gated(cgraph, i, m) && node->ne[0] % QK8_1 == 0 && total % MATRIX_ROW_PADDING == 0 && ggml_nrows(node) <= 64) {
                ggml_tensor * out = cgraph->nodes[m.out];
                int  first = i;
                bool ok    = m.w->data != nullptr && disjoint(out, m.x) && disjoint(out, m.gate) && disjoint(out, m.w);
                for (const ggml_tensor * t : m.folded) {
                    const int j = find_before(t, i);
                    ok    = ok && j >= 0 && gfu.skip_idx[j] == 0;
                    first = std::min(first, j);
                }
                m.folded.push_back(node);
                ok = ok && !ggml_cuda_graph_range_touched(cgraph, first - 1, m.out, m.x->data,    ggml_nbytes(m.x),    false, m.folded, &gfu.skip_idx) &&
                           !ggml_cuda_graph_range_touched(cgraph, first - 1, m.out, m.gate->data, ggml_nbytes(m.gate), false, m.folded, &gfu.skip_idx);
                if (ok) {
                    ggml_cuda_norm_gated & info = gfu.norm_gated[node];
                    info.x     = (const float *) m.x->data;
                    info.gate  = (const float *) m.gate->data;
                    info.w     = (const float *) m.w->data;
                    info.dst   = out;
                    info.ncols = (int) node->ne[0];
                    info.nrows = (int) ggml_nrows(node);
                    info.eps   = ggml_get_op_params_f32(node, 0);
                    local_users(out, m.out, users);
                    if (gfu.q8_1_active && out->ne[1] == 1 && read_by_matvec(out, users)) {
                        info.q8_1 = out;
                    }
                    for (const ggml_tensor * t : m.folded) {
                        if (t != node) {
                            gfu.skip_idx[find_before(t, i)] = 1;
                        }
                    }
                    gfu.skip_idx[m.out] = 2;
                    gfu.n_skip += (int) m.folded.size();
                    continue;
                }
            }
        }

        // mul_mat -> sigmoid -> mul(., other): the matvec writes sigmoid(row) * other[row] (one token)
        if (epi_gate_on && node->op == GGML_OP_MUL_MAT && single_use(node) && epilogue_matvec(node)) {
            int                 u = i + 1;
            const ggml_tensor * t = node;
            while (u < cgraph->n_nodes && cgraph->nodes[u]->op == GGML_OP_RESHAPE && cgraph->nodes[u]->src[0] == t &&
                   single_use(cgraph->nodes[u])) {
                t = cgraph->nodes[u++];
            }
            if (u + 1 >= cgraph->n_nodes) {
                continue;
            }
            const ggml_tensor * sig = cgraph->nodes[u];
            ggml_tensor *       mul = cgraph->nodes[u + 1];
            if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != t ||
                    !single_use(sig) || mul->op != GGML_OP_MUL || (mul->src[0] != sig && mul->src[1] != sig) ||
                    !ggml_cuda_can_fuse(cgraph, u, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID })) {
                continue;
            }
            const ggml_tensor * other = mul->src[0] == sig ? mul->src[1] : mul->src[0];
            const ggml_tensor * root  = other->view_src != nullptr ? other->view_src : other;
            // other exists before the matvec; the output may replace it element for element, nothing else that is read
            if (other->type != GGML_TYPE_F32 || other->data == nullptr || !ggml_is_contiguous(other) || !ggml_is_contiguous(mul) ||
                    !ggml_are_same_shape(other, sig) || !ggml_are_same_shape(mul, sig) || mul->type != GGML_TYPE_F32 ||
                    ggml_nelements(mul) != node->ne[0] || (root->op != GGML_OP_NONE && find_before(root, i) < 0) ||
                    (mul->data != other->data && ggml_cuda_ranges_overlap(mul->data, ggml_nbytes(mul), other->data, ggml_nbytes(other))) ||
                    ggml_cuda_ranges_overlap(mul->data, ggml_nbytes(mul), node->src[0]->data, ggml_nbytes(node->src[0])) ||
                    ggml_cuda_ranges_overlap(mul->data, ggml_nbytes(mul), node->src[1]->data, ggml_nbytes(node->src[1]))) {
                continue;
            }
            ggml_cuda_mm_takeover & to = gfu.mm[node];
            to.dst = mul;
            to.fusion.epi.out_mul = (const float *) other->data;
            gfu.skip_idx[u]     = 1;
            gfu.skip_idx[u + 1] = 2;
            gfu.n_skip += 2;
            // cont of the product right behind it: write the copy instead
            if (cont_on && u + 2 < cgraph->n_nodes) {
                ggml_tensor * cont = cgraph->nodes[u + 2];
                const size_t  n    = ggml_nbytes(cont);
                if (cont->op == GGML_OP_CONT && cont->src[0] == mul && single_use(mul) && cont->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(cont) && ggml_nelements(cont) == ggml_nelements(mul) && cont->data != nullptr &&
                        !(cont->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        (cont->data == other->data || !ggml_cuda_ranges_overlap(cont->data, n, other->data, ggml_nbytes(other))) &&
                        !ggml_cuda_ranges_overlap(cont->data, n, node->src[0]->data, ggml_nbytes(node->src[0])) &&
                        !ggml_cuda_ranges_overlap(cont->data, n, node->src[1]->data, ggml_nbytes(node->src[1]))) {
                    to.dst = cont;
                    gfu.skip_idx[u + 1] = 1;
                    gfu.skip_idx[u + 2] = 2;
                    gfu.n_skip++;
                }
            }
            continue;
        }

        // rms_norm -> mul(weight) of one row: the norm kernel also does the residual add in front of it and writes
        // the q8_1 copy for the matvecs behind it
        if ((norm_q8_1_on || norm_add_on) && node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL && ggml_nrows(node) <= norm_rows_max && node->ne[0] % QK8_1 == 0) {
            const ggml_tensor * out   = cgraph->nodes[i + 1];
            const ggml_tensor * x     = node->src[0];
            const ggml_tensor * w     = out->src[0] == node ? out->src[1] : out->src[0];
            const int64_t       ncols = node->ne[0];
            // rms_norm(x) * w + shift of one row
            const ggml_tensor * shift = nullptr;
            if (norm_shift_on && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_ADD && ggml_nrows(node) == 1 &&
                    ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
                const ggml_tensor * add = cgraph->nodes[i + 2];
                shift = add->src[0] == out ? add->src[1] : add->src[0];
                if (shift != out && shift->type == GGML_TYPE_F32 && shift->data != nullptr && ggml_is_contiguous(shift) && ggml_are_same_shape(shift, add) &&
                        ggml_is_contiguous(add) && ggml_are_same_shape(add, out) && disjoint(add, shift) && ggml_nelements(w) == ncols && single_use(out)) {
                    out = add;
                } else {
                    shift = nullptr;
                }
            }
            const int i_out = shift != nullptr ? i + 2 : i + 1;
            // only the plain two-node fusion carries the extra work
            if (x->type != GGML_TYPE_F32 || x->data == nullptr || !ggml_is_contiguous(x) || w == nullptr ||
                    w->type != GGML_TYPE_F32 || w->data == nullptr || !ggml_is_contiguous(w) || w->ne[0] != ncols ||
                    (w->ne[1] != 1 && w->ne[1] != node->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1 || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
                    !ggml_are_same_shape(out, node) || !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) ||
                    (shift == nullptr && i + 2 < cgraph->n_nodes && (cgraph->nodes[i + 2]->op == GGML_OP_ROPE || cgraph->nodes[i + 2]->op == GGML_OP_ADD) &&
                     (cgraph->nodes[i + 2]->src[0] == out || cgraph->nodes[i + 2]->src[1] == out))) {
                continue;
            }
            ggml_cuda_norm_row row;
            row.shift = shift != nullptr ? (const float *) shift->data : nullptr;
            if (norm_q8_1_on && gfu.q8_1_active && ncols % MATRIX_ROW_PADDING == 0) {
                local_users(out, i_out, users);
                if (read_by_matvec(out, users)) {
                    row.q8_1 = out;
                }
                for (int j : users) {
                    const ggml_tensor * r = cgraph->nodes[j];
                    if (shift == nullptr && row.q8_1 == nullptr && r->op == GGML_OP_RESHAPE && r->data == out->data && ggml_is_contiguous(r)) {
                        local_users(r, j, view_users);
                        if (read_by_matvec(r, view_users)) {
                            row.q8_1 = r;
                        }
                    }
                }
            }
            if (norm_add_on && ggml_nrows(node) == 1 && x->op == GGML_OP_ADD && !(x->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor * a  = x->src[0];
                const ggml_tensor * b  = x->src[1];
                const int           ia = find_before(x, i);
                const size_t        n  = ggml_nbytes(x);
                // sum replaces a or b element for element or lies apart; nothing between the add and the norm reads the
                // sum or writes any of the three
                if (ia >= 0 && gfu.skip_idx[ia] == 0 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && a->data != nullptr && b->data != nullptr &&
                        ggml_are_same_shape(a, x) && ggml_are_same_shape(b, x) && ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                        (x->data == a->data || !ggml_cuda_ranges_overlap(x->data, n, a->data, n)) &&
                        (x->data == b->data || !ggml_cuda_ranges_overlap(x->data, n, b->data, n)) &&
                        !ggml_cuda_graph_range_touched(cgraph, ia, i, x->data, n, true, {}, &gfu.skip_idx) &&
                        !ggml_cuda_graph_range_touched(cgraph, ia, i, a->data, n, false, {}, &gfu.skip_idx) &&
                        !ggml_cuda_graph_range_touched(cgraph, ia, i, b->data, n, false, {}, &gfu.skip_idx)) {
                    row.add_a   = (const float *) a->data;
                    row.add_b   = (const float *) b->data;
                    row.sum     = (float *) x->data;
                    row.add_idx = ia;
                    gfu.skip_idx[ia] = 2; // run by the norm kernel unless an adjacent fusion already ran it
                    gfu.n_skip++;
                }
            }
            if (row.q8_1 != nullptr || row.sum != nullptr) {
                gfu.norm[node] = row;
            }
            continue;
        }

        if (node->op != GGML_OP_GATED_DELTA_NET || node->src[6] != nullptr || (!state_on && !l2_on && !gate_on && !cont_on && !step_on)) {
            continue;
        }

        // gated_delta_net takes over the single-use producers of its inputs. A skipped producer's input must stay
        // valid up to and by the gdn (whose output the allocator may place on memory that died at the producer);
        // skipped producers of this gdn do not count as writers, so a second round can accept what the first rejected.
        const bool short_batch = node->src[2]->ne[2] <= 32; // decode and verify: the token loop would repeat the folded work
        auto strip_reshape = [&](const ggml_tensor * t) {
            while (t->op == GGML_OP_RESHAPE && single_use(t)) {
                t = t->src[0];
            }
            return t;
        };
        auto untouched = [&](const ggml_tensor * t, int i_first, int i_end, const std::vector<const ggml_tensor *> & ignore) {
            return t->data != nullptr &&
                !ggml_cuda_graph_range_touched(cgraph, i_first, i_end, t->data, ggml_nbytes(t), false, ignore, &gfu.skip_idx);
        };
        auto mark = [&](int idx) {
            gfu.skip_idx[idx] = 1;
            gfu.n_skip++;
        };

        // one token of a delta product layer: the kernel does everything between the projections and the op
        bool has_step = false;
        ggml_cuda_gdn_step_match step;
        if (step_on && ggml_cuda_match_gdn_step(cgraph, node, step)) {
            int  first = i;
            bool ok    = (uintptr_t) step.q->data % sizeof(float4) == 0 && (uintptr_t) step.k->data % sizeof(float4) == 0 &&
                         step.g_bias->data != nullptr && step.g_a->data != nullptr;
            for (const ggml_tensor * t : step.folded) {
                const int j = find_before(t, i);
                ok    = ok && j >= 0 && gfu.skip_idx[j] == 0;
                first = std::min(first, j);
            }
            for (const ggml_tensor * t : { step.q, step.k, step.v, step.beta, step.g }) {
                ok = ok && untouched(t, first - 1, i + 1, step.folded);
            }
            if (ok) {
                ggml_cuda_gdn_step & to = gfu.gdn_step[node];
                to.q       = (const float *) step.q->data;
                to.k       = (const float *) step.k->data;
                to.v       = (const float *) step.v->data;
                to.beta    = (const float *) step.beta->data;
                to.g       = (const float *) step.g->data;
                to.g_bias  = (const float *) step.g_bias->data;
                to.g_a     = (const float *) step.g_a->data;
                to.q_eps   = ggml_get_op_params_f32(step.q_norm, 0);
                to.k_eps   = ggml_get_op_params_f32(step.k_norm, 0);
                to.q_scale = step.q_scale;
                to.k_scale = step.k_scale;
                for (const ggml_tensor * t : step.folded) {
                    mark(find_before(t, i));
                }
                has_step = true;
            }
        }

        for (int round = 0; round < 2; ++round) {
            const int n_before = gfu.n_skip;
            const auto it = gfu.gdn.find(node);
            const bool has_state = it != gfu.gdn.end() && it->second.state_ids != nullptr;
            const bool has_l2    = has_step || (it != gfu.gdn.end() && it->second.q_src != nullptr);
            const bool has_gate  = has_step || (it != gfu.gdn.end() && it->second.g_raw != nullptr);
            const bool has_beta  = has_step || (it != gfu.gdn.end() && it->second.beta_raw != nullptr);

            // g = scale(sigmoid(mul(x, a per head))) (KDA): the kernel applies the three ops
            if (gate_on && short_batch && !has_gate) {
                const ggml_tensor * sc = strip_reshape(node->src[3]);
                const ggml_tensor * sg = sc->op == GGML_OP_SCALE && single_use(sc) ? sc->src[0] : nullptr;
                const ggml_tensor * mu = sg != nullptr && sg->op == GGML_OP_UNARY && ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID &&
                                         single_use(sg) ? sg->src[0] : nullptr;
                if (mu != nullptr && mu->op == GGML_OP_MUL && single_use(mu) && ggml_get_op_params_f32(sc, 1) == 0.0f &&
                        node->src[3]->ne[0] == node->src[2]->ne[0]) {
                    const ggml_tensor * x = mu->src[0];
                    const ggml_tensor * a = mu->src[1];
                    const int64_t n_head = node->src[2]->ne[1];
                    const int im = find_before(mu, i);
                    const int ig = find_before(sg, i);
                    const int ic = find_before(sc, i);
                    if (im >= 0 && ig >= 0 && ic >= 0 && x->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && a->data != nullptr &&
                            ggml_is_contiguous(x) && ggml_is_contiguous(a) && ggml_is_contiguous(sc) &&
                            ggml_are_same_shape(x, mu) && ggml_nelements(x) == ggml_nelements(node->src[3]) &&
                            x->ne[0] == node->src[2]->ne[0] && x->ne[1] == n_head &&
                            a->ne[0] == 1 && a->ne[1] == n_head && ggml_nelements(a) == n_head &&
                            untouched(x, im, i + 1, { mu, sg, sc })) {
                        mark(im);
                        mark(ig);
                        mark(ic);
                        ggml_cuda_gdn_prologue & pro = gfu.gdn[node];
                        pro.g_raw   = (const float *) x->data;
                        pro.g_a     = (const float *) a->data;
                        pro.g_scale = ggml_get_op_params_f32(sc, 0);
                    }
                }
            }

            // beta = sigmoid(x): the kernel applies the sigmoid
            if (gate_on && short_batch && !has_beta) {
                const ggml_tensor * sig = strip_reshape(node->src[4]);
                if (sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && single_use(sig) &&
                        sig->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(sig) && ggml_is_contiguous(sig->src[0]) &&
                        ggml_nelements(sig) == ggml_nelements(node->src[4])) {
                    const int is = find_before(sig, i);
                    if (is >= 0 && untouched(sig->src[0], is, i + 1, { sig })) {
                        mark(is);
                        gfu.gdn[node].beta_raw = (const float *) sig->src[0]->data;
                    }
                }
            }

            // l2_norm(q), l2_norm(k): the kernel normalizes
            if (l2_on && short_batch && !has_l2 && node->src[0]->op == GGML_OP_L2_NORM && node->src[1]->op == GGML_OP_L2_NORM &&
                    node->src[0] != node->src[1]) {
                const ggml_tensor * lq = node->src[0];
                const ggml_tensor * lk = node->src[1];
                const ggml_tensor * q  = lq->src[0];
                const ggml_tensor * k  = lk->src[0];
                const int iq = find_before(lq, i);
                const int ik = find_before(lk, i);
                if (iq >= 0 && ik >= 0 && single_use(lq) && single_use(lk) && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(q, lq) && ggml_are_same_shape(k, lk) && ggml_is_contiguous_rows(q) &&
                        ggml_is_contiguous_rows(k) && ggml_are_same_stride(q, k) &&
                        untouched(q, iq, i + 1, { lq, lk }) && untouched(k, ik, i + 1, { lq, lk })) {
                    mark(iq);
                    mark(ik);
                    ggml_cuda_gdn_prologue & pro = gfu.gdn[node];
                    pro.q_src = q;
                    pro.k_src = k;
                    pro.q_eps = ggml_get_op_params_f32(lq, 0);
                    pro.k_eps = ggml_get_op_params_f32(lk, 0);
                }
            }

            // state = get_rows(states, ids) of one sequence: the kernel reads the cache row.
            // The cache must not change between the gather and the gdn, the ids not up to and by the gdn.
            if (state_on && !has_state && node->src[2]->ne[3] == 1) {
                const ggml_tensor * last = node->src[5];
                const ggml_tensor * gr   = last;
                while (gr->op == GGML_OP_RESHAPE && single_use(gr)) {
                    gr = gr->src[0];
                }
                const int ir = find_before(gr, i);
                if (ir >= 0 && gr->op == GGML_OP_GET_ROWS && single_use(gr) && gr->src[0]->type == GGML_TYPE_F32 &&
                        gr->src[1]->type == GGML_TYPE_I32 && gr->src[0]->nb[0] == sizeof(float) && gr->src[0]->ne[2] == 1 &&
                        gr->src[0]->ne[3] == 1 && ggml_nelements(gr->src[1]) == 1 && ggml_is_contiguous(gr) &&
                        ggml_nbytes(last) == (size_t) gr->src[0]->ne[0] * sizeof(float) &&
                        untouched(gr->src[0], ir, i, { node }) && untouched(gr->src[1], ir, i + 1, {})) {
                    mark(ir);
                    ggml_cuda_gdn_prologue & pro = gfu.gdn[node];
                    pro.state_rows       = (const float *) gr->src[0]->data;
                    pro.state_ids        = (const int32_t *) gr->src[1]->data;
                    pro.state_row_stride = gr->src[0]->nb[1] / sizeof(float);
                }
            }

            if (gfu.n_skip == n_before) {
                break;
            }
        }

        // cont(view of the attention output) -> rms_norm * weight: the norm reads the gdn output, the copy is dropped.
        // For the allocator the gdn output dies at the cont, so only views may lie between the cont and the norm, and
        // the norm output may replace its input element for element but not overlap it otherwise.
        if (cont_on && node->type == GGML_TYPE_F32 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const size_t n_attn = (size_t) node->src[2]->ne[0] * node->src[2]->ne[1] * node->src[2]->ne[2] * node->src[2]->ne[3] *
                                  sizeof(float);
            int ic = -1;
            for (int j = i + 1; j < cgraph->n_nodes && j < i + 16 && ic < 0; ++j) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == node &&
                        n->src[0]->view_offs == 0) {
                    ic = j;
                }
            }
            int in = ic < 0 ? -1 : ic + 1;
            while (in >= 0 && in < cgraph->n_nodes && cgraph->nodes[in]->op == GGML_OP_RESHAPE &&
                   cgraph->nodes[in]->src[0] == cgraph->nodes[in - 1] && single_use(cgraph->nodes[in])) {
                in++;
            }
            if (in > 0 && in + 1 < cgraph->n_nodes) {
                const ggml_tensor * cont = cgraph->nodes[ic];
                const ggml_tensor * norm = cgraph->nodes[in];
                const ggml_tensor * out  = cgraph->nodes[in + 1];
                if (single_use(cont->src[0]) && single_use(cont) && cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) &&
                        ggml_is_contiguous(cont->src[0]) && ggml_nbytes(cont) == n_attn && ggml_nbytes(cont->src[0]) == n_attn &&
                        norm->op == GGML_OP_RMS_NORM && norm->src[0] == cgraph->nodes[in - 1] && ggml_nbytes(norm) == n_attn &&
                        ggml_cuda_can_fuse(cgraph, in, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) &&
                        !(in + 2 < cgraph->n_nodes && (cgraph->nodes[in + 2]->op == GGML_OP_ROPE || cgraph->nodes[in + 2]->op == GGML_OP_ADD) &&
                          (cgraph->nodes[in + 2]->src[0] == out || cgraph->nodes[in + 2]->src[1] == out)) &&
                        gfu.norm.find(norm) == gfu.norm.end() &&
                        (out->data == node->data || !ggml_cuda_ranges_overlap(out->data, ggml_nbytes(out), node->data, n_attn))) {
                    gfu.norm_src[norm] = (const float *) node->data;
                    gfu.skip_idx[ic] = 1;
                    gfu.n_skip++;
                }
            }
        }
    }

    // conv_state = get_rows(cache, ids) of one sequence, read only by conv epilogues: they read the cache row.
    // Every epilogue rewrites exactly the part of the row it reads (one thread per conv row), so the copies into the
    // cache of the same group do not count as writers; the ids must stay valid up to the last epilogue.
    if (conv_state_on && !gfu.mm.empty()) {
        std::unordered_map<const ggml_tensor *, std::vector<ggml_cuda_mm_takeover *>> groups; // by get_rows node
        for (auto & [mm, to] : gfu.mm) {
            const ggml_tensor * a = to.conv_a;
            if (a != nullptr && (a->op == GGML_OP_VIEW || a->op == GGML_OP_RESHAPE) && a->view_src != nullptr && a->view_src->op == GGML_OP_GET_ROWS &&
                    a->src[0] == a->view_src) {
                groups[a->view_src].push_back(&to);
            }
        }
        std::unordered_map<const ggml_tensor *, int> index; // of the get_rows nodes and the epilogue outputs
        for (const auto & [gr, tos] : groups) {
            index[gr] = -1;
            for (const ggml_cuda_mm_takeover * to : tos) {
                index[to->conv_out != nullptr ? to->conv_out : to->dst] = -1;
            }
        }
        for (int j = 0; j < cgraph->n_nodes && !index.empty(); ++j) {
            const auto it = index.find(cgraph->nodes[j]);
            if (it != index.end()) {
                it->second = j;
            }
        }
        for (auto & [gr, tos] : groups) {
            const ggml_tensor * cache = gr->src[0];
            const ggml_tensor * ids   = gr->src[1];
            if ((int32_t) tos.size() != ggml_cuda_graph_use_count(cgraph, gr) || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    gr->type != GGML_TYPE_F32 || cache->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                    ggml_nelements(ids) != 1 || cache->nb[0] != sizeof(float) || cache->ne[2] != 1 || cache->ne[3] != 1 ||
                    cache->data == nullptr || ids->data == nullptr || !ggml_is_contiguous(gr)) {
                continue;
            }
            const size_t row_bytes = cache->nb[1];
            const int    ir        = index[gr];
            int          i_last    = -1;
            bool         ok        = true;
            std::vector<const ggml_tensor *> own;
            for (const ggml_cuda_mm_takeover * to : tos) {
                const size_t offs = (const char *) to->conv_a->data - (const char *) gr->data;
                ok = ok && ggml_cuda_graph_use_count(cgraph, to->conv_a) == 1 && offs + ggml_nbytes(to->conv_a) <= row_bytes;
                for (int k = 0; k < 2 && ok; ++k) {
                    const char * dst = (const char *) to->fusion.epi.conv_dst[k];
                    if (dst != nullptr) {
                        ok = dst >= (const char *) cache->data && dst < (const char *) cache->data + ggml_nbytes(cache) &&
                             (size_t) (dst - (const char *) cache->data) % row_bytes == offs;
                        own.push_back(to->conv_cpy[k]);
                    }
                }
                i_last = std::max(i_last, index[to->conv_out != nullptr ? to->conv_out : to->dst]);
            }
            if (!ok || ir < 0 || i_last < ir ||
                    ggml_cuda_graph_range_touched(cgraph, ir, i_last + 1, cache->data, ggml_nbytes(cache), false, own, &gfu.skip_idx) ||
                    ggml_cuda_graph_range_touched(cgraph, ir, i_last + 1, ids->data, ggml_nbytes(ids), false, {}, &gfu.skip_idx)) {
                continue;
            }
            for (ggml_cuda_mm_takeover * to : tos) {
                const size_t offs = (const char *) to->conv_a->data - (const char *) gr->data;
                to->fusion.epi.conv_state      = (const float *) ((const char *) cache->data + offs);
                to->fusion.epi.conv_ids        = (const int32_t *) ids->data;
                to->fusion.epi.conv_row_stride = row_bytes / sizeof(float);
            }
            gfu.skip_idx[ir] = 1;
            gfu.n_skip++;
        }
    }

    if (trace) {
        static int     n_traced = 0;
        static int64_t t_total  = 0;
        const int64_t  t_plan   = ggml_time_us() - t_start;
        t_total += t_plan;
        if (n_traced++ < 20 || n_traced % 200 == 0) {
            int n_state = 0, n_l2 = 0, n_gate = 0, n_beta = 0;
            for (const auto & [gdn, pro] : gfu.gdn) {
                n_state += pro.state_ids != nullptr;
                n_l2    += pro.q_src != nullptr;
                n_gate  += pro.g_raw != nullptr;
                n_beta  += pro.beta_raw != nullptr;

            }
            int n_econv = 0, n_estate = 0, n_egate = 0, n_eweight = 0, n_nq8 = 0, n_nadd = 0, n_nshift = 0;
            int n_escale = 0, n_erelu = 0, n_narrow = 0;
            for (const auto & [norm, row] : gfu.norm) {
                n_nq8    += row.q8_1 != nullptr;
                n_nadd   += row.sum != nullptr;
                n_nshift += row.shift != nullptr;
            }
            for (const auto & [mm, to] : gfu.mm) {
                n_econv   += to.fusion.epi.conv_w != nullptr;
                n_estate  += to.fusion.epi.conv_ids != nullptr;
                n_egate   += to.fusion.epi.out_mul != nullptr;
                n_eweight += to.fusion.epi.chan_weight != nullptr;
                n_escale  += to.fusion.epi.out_scale != nullptr;
                n_erelu   += to.fusion.epi.relu_sqr != 0;
                n_narrow  += to.narrow_bias != nullptr;
            }
            fprintf(stderr, "ggml_cuda: graph fusion plan %d: nodes %d, conv %zu (residual %d), gdn %zu (state %d, l2 %d, gate %d, beta %d, cont %d), "
                    "gdn steps %zu, matvec epilogues %zu (conv %d, cache state %d, gate %d, weight %d, scale %d, relu %d, narrow %d), "
                    "norm rows %zu (q8_1 %d, add %d, shift %d), gated norms %zu, "
                    "bias sums %zu, skipped %d, %.3f ms (total %.1f ms)\n",
                    n_traced, cgraph->n_nodes, gfu.conv.size(), gfu.n_conv_res, gfu.gdn.size(), n_state, n_l2, n_gate, n_beta, (int) gfu.norm_src.size(),
                    gfu.gdn_step.size(), gfu.mm.size(), n_econv, n_estate, n_egate, n_eweight, n_escale, n_erelu, n_narrow,
                    gfu.norm.size(), n_nq8, n_nadd, n_nshift, gfu.norm_gated.size(), gfu.bias_sum.size(), gfu.n_skip,
                    t_plan / 1000.0, t_total / 1000.0);
        }
    }
}

// Returns false if graph instantiate OOMed after eviction; caller must rerun eager.
static bool ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            ggml_cuda_graph_fusion_plan(cuda_ctx, cgraph, should_launch_concurrent_events);
            ggml_cuda_graph_fusion * gfu = cuda_ctx->graph_fusion;
            // a node that writes the source of the reused q8_1 copy invalidates it
            const auto q8_1_note = [gfu](const ggml_tensor * n) {
                if (gfu != nullptr && gfu->q8_1_active && !ggml_cuda_is_view_or_noop(n) && n->data != nullptr) {
                    gfu->q8_1_written(n->data, ggml_nbytes(n));
                }
            };

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, node);
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                if (gfu != nullptr && gfu->n_skip > 0 && gfu->skip_idx[i]) {
                    q8_1_note(node);
                    ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, node);
                    continue;
                }
                if (gfu != nullptr && gfu->q8_1_active) {
                    gfu->q8_1_settle();
                }

                if (gfu != nullptr && !gfu->mm.empty()) {
                    const auto it = gfu->mm.find(node);
                    if (it != gfu->mm.end()) {
                        ggml_tensor * dst = it->second.dst;
                        ggml_tensor   column;
                        if (it->second.narrow_bias != nullptr) {
                            ggml_cuda_mul_mat_vec_q_narrow(*cuda_ctx, node, it->second.narrow_bias, dst, it->second.q8_1);
                            q8_1_note(dst);
                            ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, node);
                            continue;
                        }
                        if (node->op == GGML_OP_MUL_MAT) {
                            // the output of the nodes behind the matvec, as the one column it writes
                            memcpy(&column, dst, sizeof(column));
                            column.ne[0] = ggml_nelements(dst);
                            column.nb[0] = sizeof(float);
                            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                                column.ne[d] = 1;
                                column.nb[d] = column.ne[0] * sizeof(float);
                            }
                            dst = &column;
                        }
                        ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1],
                                                node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr, dst, &it->second.fusion);
                        q8_1_note(it->second.dst);
                        if (it->second.conv_out != nullptr) {
                            q8_1_note(it->second.conv_out);
                        }
                        ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, node);
                        continue;
                    }
                }

                if (gfu != nullptr && !gfu->norm_gated.empty()) {
                    const auto it = gfu->norm_gated.find(node);
                    if (it != gfu->norm_gated.end()) {
                        ggml_cuda_op_rms_norm_gated(*cuda_ctx, it->second);
                        q8_1_note(it->second.dst);
                        ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, node);
                        continue;
                    }
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    for (int observed = i; observed <= i + nodes_to_skip; ++observed) {
                        if (gfu != nullptr && !gfu->ran_idx.empty()) {
                            gfu->ran_idx[observed] = 1;
                        }
                        q8_1_note(cgraph->nodes[observed]);
                        ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, cgraph->nodes[observed]);
                    }
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                q8_1_note(node);
                ggml_cuda_expert_bridge_observe(cuda_ctx, cgraph, node);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

            if (gfu != nullptr) {
                gfu->skip_idx.clear();
                gfu->ran_idx.clear();
                gfu->n_skip = 0;
                gfu->conv.clear();
                gfu->gdn.clear();
                gfu->gdn_step.clear();
                gfu->norm_gated.clear();
                gfu->mm.clear();
                gfu->norm.clear();
                gfu->norm_src.clear();
                gfu->bias_sum.clear();
                gfu->q8_1_active = false;
                gfu->q8_1_reset();
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            cudaError_t err = cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
            if (err == cudaErrorMemoryAllocation) {
                ggml_cuda_evict_graphs(cuda_ctx, graph_key);
                err = cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
            }
            if (err == cudaErrorMemoryAllocation) {
                GGML_LOG_WARN("%s: cudaGraphInstantiate OOM, falling back to eager compute this launch\n", __func__);
                (void) cudaGetLastError();
                if (graph->graph != nullptr) {
                    CUDA_CHECK(cudaGraphDestroy(graph->graph));
                    graph->graph = nullptr;
                }
                // Do not permanently disable graphs: the next phase switch /
                // request can recapture after VRAM is freed (shrink or evict).
                graph->warmup_complete = false;
                return false;
            }
            CUDA_CHECK(err);
            if (ggml_cuda_mem_trace_enabled()) {
                ggml_cuda_graph_mem_trace(cuda_ctx, graph->graph);
            }
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
    return true;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // an unchanged graph (same uid) keeps its verdict; the check walks every node (~40 us for 3000 nodes).
        // GGML_CUDA_GRAPH_COMPAT_CACHE=0 checks every time.
        static const bool compat_cache = [] {
            const char * env = getenv("GGML_CUDA_GRAPH_COMPAT_CACHE");
            return env == nullptr || atoi(env) != 0;
        }();
        bool graph_compatible;
        if (compat_cache && cgraph->uid != 0 && cgraph->uid == graph->compat_uid) {
            graph_compatible = graph->compat;
        } else {
            graph_compatible   = ggml_cuda_graph_check_compability(cgraph);
            graph->compat_uid  = cgraph->uid;
            graph->compat      = graph_compatible;
        }
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    try {
        if (!ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key)) {
            // Instantiate OOM: captured work never launched. Replay eager.
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, graph_key);
        }
    } catch (const std::bad_alloc &) {
        GGML_LOG_ERROR("%s: CUDA pool OOM during graph compute\n", __func__);
        (void) cudaGetLastError();
        if (use_cuda_graph && cuda_graph_update_required) {
            cudaGraph_t abandoned = nullptr;
            (void) cudaStreamEndCapture(cuda_ctx->stream(), &abandoned);
            if (abandoned) {
                (void) cudaGraphDestroy(abandoned);
            }
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        }
        return GGML_STATUS_ALLOC_FAILED;
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// Move every ssm_conv that reads a concat (with its bias add / silu and the views it needs) right behind the last
// node that reads the concat, so that the concat sources are still live when the conv takes over the concat
// (see ggml_cuda_graph_fusion_plan). Runs before the split is allocated.
static void ggml_cuda_graph_reorder_conv_concat(ggml_cgraph * cgraph) {
    for (int p = 0; p < cgraph->n_nodes; ++p) {
        ggml_tensor * conv = cgraph->nodes[p];
        if (conv->op != GGML_OP_SSM_CONV || conv->src[0]->op != GGML_OP_CONCAT) {
            continue;
        }
        const ggml_tensor * concat = conv->src[0];
        int q = p - 1;
        while (q >= 0 && cgraph->nodes[q] != concat) {
            q--;
        }
        if (q < 0) {
            continue;
        }
        const int q_concat = q;
        for (int j = q_concat + 1; j < p; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = cgraph->nodes[j]->src[s];
                if (src != nullptr && (src == concat || src->view_src == concat)) {
                    q = j;
                }
            }
        }
        if (q + 1 >= p) {
            continue;
        }
        // nodes to move: the conv, its bias add / unary chain, and no-op views in (q, p) among their sources
        int end = p + 1;
        while (end < cgraph->n_nodes && end < p + 3 && cgraph->nodes[end]->src[0] == cgraph->nodes[end - 1] &&
                (cgraph->nodes[end]->op == GGML_OP_ADD || cgraph->nodes[end]->op == GGML_OP_UNARY)) {
            end++;
        }
        std::vector<char> move(end - q - 1, 0);
        for (int j = p; j < end; ++j) {
            move[j - q - 1] = 1;
        }
        bool ok = true;
        for (int j = end - 1; j > q && ok; --j) {
            if (!move[j - q - 1]) {
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                const ggml_tensor * src = cgraph->nodes[j]->src[s];
                if (src == nullptr) {
                    continue;
                }
                for (int k = q + 1; k < j; ++k) {
                    if (cgraph->nodes[k] == src) {
                        if (k >= p || ggml_cuda_is_view_or_noop(src)) {
                            move[k - q - 1] = 1;
                        } else {
                            ok = false;
                        }
                        break;
                    }
                }
            }
        }
        if (!ok) {
            continue;
        }
        std::vector<ggml_tensor *> order;
        order.reserve(end - q - 1);
        for (int pass = 1; pass >= 0; --pass) {
            for (int j = q + 1; j < end; ++j) {
                if (move[j - q - 1] == pass) {
                    order.push_back(cgraph->nodes[j]);
                }
            }
        }
        std::copy(order.begin(), order.end(), cgraph->nodes + q + 1);
    }
}

// Before the memory plan: move the single-use activation chains that feed a gated_delta_net (gate, beta, l2_norm,
// state gather) directly in front of it. Their inputs then stay allocated until the kernel that folds them reads them.
static void ggml_cuda_graph_reorder_gdn_inputs(ggml_cgraph * cgraph) {
    std::vector<int>           chain;
    std::vector<char>          move;
    std::vector<ggml_tensor *> order;
    for (int p = 0; p < cgraph->n_nodes; ++p) {
        const ggml_tensor * gdn = cgraph->nodes[p];
        if (gdn->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        chain.clear();
        for (int s = 0; s < 6; ++s) {
            // not v (src 2): its producers are fused among themselves (conv + silu)
            const ggml_tensor * t = s == 2 ? nullptr : gdn->src[s];
            while (t != nullptr && ggml_cuda_graph_use_count(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const bool last = t->op == GGML_OP_L2_NORM || t->op == GGML_OP_GET_ROWS;
                const bool gate = t->op == GGML_OP_UNARY && (ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID ||
                                                             ggml_get_unary_op(t) == GGML_UNARY_OP_SOFTPLUS);
                if (!last && !gate && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_SCALE && t->op != GGML_OP_MUL) {
                    break;
                }
                int j = p - 1;
                while (j >= 0 && cgraph->nodes[j] != t) {
                    j--;
                }
                if (j < 0) {
                    break;
                }
                chain.push_back(j);
                if (last) {
                    break;
                }
                t = t->src[0];
            }
        }
        if (chain.empty()) {
            continue;
        }
        const int first = *std::min_element(chain.begin(), chain.end());
        move.assign(p - first, 0);
        for (int j : chain) {
            move[j - first] = 1;
        }
        order.clear();
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = first; j < p; ++j) {
                if (move[j - first] == pass) {
                    order.push_back(cgraph->nodes[j]);
                }
            }
        }
        std::copy(order.begin(), order.end(), cgraph->nodes + first);
    }
}

// Before the memory plan: move the add chain that sums the rows of one tensor into the bias of a matvec (MoE expert
// outputs, see the bias sum epilogue) directly in front of that matvec. The rows then stay allocated until the
// matvec reads them.
static void ggml_cuda_graph_reorder_bias_sum(ggml_cgraph * cgraph) {
    std::vector<char>          move;
    std::vector<ggml_tensor *> order;
    for (int p = 0; p + 1 < cgraph->n_nodes; ++p) {
        const ggml_tensor * mm  = cgraph->nodes[p];
        const ggml_tensor * add = cgraph->nodes[p + 1];
        if (mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD || (add->src[0] != mm && add->src[1] != mm)) {
            continue;
        }
        const ggml_tensor * t = add->src[0] == mm ? add->src[1] : add->src[0];
        int  first = p;
        int  n_add = 0;
        bool ok    = true;
        move.assign(p, 0);
        auto take = [&](const ggml_tensor * n) {
            int j = p - 1;
            while (j >= 0 && cgraph->nodes[j] != n) {
                j--;
            }
            if (j < 0 || ggml_cuda_graph_use_count(cgraph, n) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return false;
            }
            move[j] = 1;
            first   = std::min(first, j);
            return true;
        };
        while (ok && t->op == GGML_OP_ADD && t->src[1]->op == GGML_OP_VIEW) {
            ok = take(t) && take(t->src[1]);
            t  = t->src[0];
            n_add++;
        }
        if (!ok || n_add < 2 || t->op != GGML_OP_VIEW || !take(t) || first + 1 >= p) {
            continue;
        }
        order.clear();
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = first; j < p; ++j) {
                if (move[j] == pass) {
                    order.push_back(cgraph->nodes[j]);
                }
            }
        }
        std::copy(order.begin(), order.end(), cgraph->nodes + first);
    }
}

// Before the memory plan: a kernel that takes over the work of earlier nodes reads their inputs later than the graph says.
// Name such an input as an unused source of a later node, then its memory stays allocated until that node has its own.
static void ggml_cuda_graph_keep_until(const ggml_cgraph * cgraph, int i, const ggml_tensor * t) {
    ggml_tensor * node = cgraph->nodes[i];
    ggml_tensor * root = const_cast<ggml_tensor *>(t->view_src != nullptr ? t->view_src : t);
    int free_slot = -1;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (node->src[s] == root) {
            return;
        }
        if (s > 6 && node->src[s] == nullptr) { // 6: parent ids of gated_delta_net
            free_slot = s;
        }
    }
    if (free_slot < 0 || root->op == GGML_OP_NONE) {
        return;
    }
    // it must come from this split, and a later user keeps it anyway
    bool found = false;
    for (int j = 0; j < i && !found; ++j) {
        found = cgraph->nodes[j] == root;
    }
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 64 && found; ++j) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (cgraph->nodes[j]->src[s] == root) {
                found = false;
            }
        }
    }
    if (found) {
        node->src[free_slot] = root;
    }
}

static void ggml_cuda_graph_keep_fusion_inputs(ggml_cgraph * cgraph, bool step_on, bool norm_gate_on) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (step_on && node->op == GGML_OP_GATED_DELTA_NET) {
            ggml_cuda_gdn_step_match m;
            if (!ggml_cuda_match_gdn_step(cgraph, node, m)) {
                continue;
            }
            for (const ggml_tensor * t : { m.q, m.k, m.v, m.beta, m.g }) {
                ggml_cuda_graph_keep_until(cgraph, i, t);
            }
            // the conv in front: its output must not replace the old conv state (see the conv fusion)
            const ggml_tensor * silu = m.v->view_src;
            const ggml_tensor * conv = silu != nullptr && silu->op == GGML_OP_UNARY ? silu->src[0] : nullptr;
            if (conv != nullptr && conv->op == GGML_OP_SSM_CONV && conv->src[0]->op == GGML_OP_CONCAT) {
                for (int j = i - 1; j >= 0; --j) {
                    if (cgraph->nodes[j] == silu) {
                        ggml_cuda_graph_keep_until(cgraph, j, conv->src[0]->src[0]);
                        break;
                    }
                }
            }
        } else if (norm_gate_on && node->op == GGML_OP_RMS_NORM) {
            ggml_cuda_norm_gated_match m;
            if (ggml_cuda_match_norm_gated(cgraph, i, m)) {
                ggml_cuda_graph_keep_until(cgraph, m.out, m.x);
                ggml_cuda_graph_keep_until(cgraph, m.out, m.gate);
            }
        }
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    // GGML_CUDA_CONV_CONCAT_REORDER=0 (default 1) keeps the node order: the fusion then only takes concats whose conv
    // follows without conflicting writes, and the allocation stays that of the unfused graph (the reorder moved the
    // convs and grew the Inkling compute buffer by 127 MiB).
    static const bool conv_concat_reorder = [] {
        const char * env = getenv("GGML_CUDA_CONV_CONCAT_REORDER");
        return env == nullptr || atoi(env) != 0;
    }();
    static const bool conv_concat_fusion = ggml_cuda_env_flag("GGML_CUDA_CONV_CONCAT_FUSION") &&
                                           !ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION") && conv_concat_reorder;
    if (conv_concat_fusion) {
        ggml_cuda_graph_reorder_conv_concat(cgraph);
    }
    static const bool gdn_gate_fusion = ggml_cuda_env_flag("GGML_CUDA_GDN_GATE_FUSION") &&
                                        !ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    if (gdn_gate_fusion) {
        ggml_cuda_graph_reorder_gdn_inputs(cgraph);
    }
    static const bool bias_sum_fusion = ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_BIAS") && ggml_cuda_env_flag("GGML_CUDA_MMVQ_EPI_BIAS_SUM") &&
                                        !ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    if (bias_sum_fusion) {
        ggml_cuda_graph_reorder_bias_sum(cgraph);
    }
    static const bool no_fusion    = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    static const bool step_on      = !no_fusion && ggml_cuda_env_flag("GGML_CUDA_GDN_STEP_FUSION");
    static const bool norm_gate_on = !no_fusion && ggml_cuda_env_flag("GGML_CUDA_NORM_GATE_FUSION");
    if (step_on || norm_gate_on) {
        ggml_cuda_graph_keep_fusion_inputs(cgraph, step_on, norm_gate_on);
    }

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    static const int max_fan_out = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_OPT_MAX_FANOUT");
        return env != nullptr ? std::max(3, std::min(atoi(env), GGML_CUDA_MAX_STREAMS)) : 3;
    }();

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

void ggml_backend_cuda_evict_graphs(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
#ifdef USE_CUDA_GRAPH
    const size_t n_graphs = cuda_ctx->cuda_graphs.size();
    ggml_cuda_evict_graphs(cuda_ctx, nullptr);
    if (ggml_cuda_mem_trace_enabled()) {
        ggml_cuda_mem_trace("graph_evict", 0, cuda_ctx, (int64_t) n_graphs);
    }
#else
    GGML_UNUSED(cuda_ctx);
#endif
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device, enum ggml_backend_dev_type * type = nullptr) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    if (type) {
        *type = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
    }

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (physical device " + std::to_string(info.devices[device].physical_device) +
                       ", virtual device " + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    enum ggml_backend_dev_type type;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    return ctx->type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        // GGML_CUDA_UNARY_STRIDED: 1 (default) runs non-contiguous inputs with the strided kernel
                        // (as upstream), 0 sends them to the CPU as before. XIELU has no strided kernel.
                        static const bool strided = [] {
                            const char * v = getenv("GGML_CUDA_UNARY_STRIDED");
                            return !(v && v[0] == '0');
                        }();
                        if (ggml_is_contiguous(op->src[0])) {
                            return true;
                        }
                        return strided && ggml_get_unary_op(op) != GGML_UNARY_OP_XIELU &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
                    }
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                if (ggml_type_is_exl3(a->type)) {
                    return op->op == GGML_OP_MUL_MAT && ggml_cuda_exl3_supports_mul_mat(op);
                }
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_TURBO4_K:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_GET_ROWS_MEAN:
            {
                const ggml_type t = op->src[0]->type;
                return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                               (op->type == GGML_TYPE_TURBO4_K && op->ne[0] % QK_TURBO4_K == 0)) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_TURBO4_WHT:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(op->src[0]) && op->src[0]->ne[0] % QK_TURBO4_K == 0;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_MHC_ROUTE:
        case GGML_OP_MHC_MERGE:
            // the graph builders check types and unit stride; two streams only
            return op->src[0]->ne[3] == 1;
        case GGML_OP_TOP_K_MASK:
            return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ROUND_NVFP4:
            return true;
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            if (op->src[0]->ne[1] % 128 != 0) {
                return false;
            }
            return op->src[2] == nullptr ||
                (op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[2]) &&
                 ggml_nelements(op->src[2]) == op->ne[1] * op->ne[2]);
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return true;
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= 1024;
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            if (op->src[6] == nullptr && !ggml_gated_delta_net_is_basic(op) &&
                    ((op->src[0]->ne[0] != 64 && op->src[0]->ne[0] != 128) || op->src[2]->ne[0] % 16 != 0)) {
                return false; // only in the kernel with four columns per warp
            }
            return op->src[6] == nullptr ||
                (ggml_get_op_params_i32(op, 0) == 1 &&
                 op->src[6]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[6]) &&
                 ggml_nelements(op->src[6]) == op->src[2]->ne[2] * op->src[2]->ne[3]);
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (!op->src[3] || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// ggml_backend_queue_ahead_i: device work queued behind a wait on a host word. Only captured graphs qualify: an eager
// or capturing evaluation may synchronize the stream, which would never return while the stream waits for the host.
static bool ggml_backend_cuda_queue_graph_ready(ggml_backend_t backend, ggml_cgraph * cgraph) {
#ifdef USE_CUDA_GRAPH
    if (cgraph->n_nodes == 0 || cgraph->uid == 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const ggml_cuda_graph * graph = cuda_ctx->cuda_graph(ggml_cuda_graph_get_key(cgraph));
    return graph->is_enabled() && graph->warmup_complete && graph->instance != nullptr &&
        graph->uid == cgraph->uid && graph->compat_uid == cgraph->uid && graph->compat;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(cgraph);
    return false;
#endif
}

static bool ggml_backend_cuda_queue_copy_ready(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * dst) {
    const ggml_backend_cuda_context * cuda_ctx = (const ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
    return buf_src != nullptr && buf_dst != nullptr && ggml_backend_buft_is_cuda_host(buf_src->buft) &&
        ggml_backend_buffer_is_cuda(buf_dst) &&
        ((const ggml_backend_cuda_buffer_context *) buf_dst->context)->device == cuda_ctx->device &&
        ggml_is_contiguous(src) && ggml_are_same_layout(src, dst);
}

static uint32_t ggml_backend_cuda_flag_wait(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (cuda_ctx->host_flag_failed) {
        return 0;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    if (cuda_ctx->host_flag == nullptr) {
        void * ptr = nullptr;
        if (cudaMallocHost(&ptr, 4096) != cudaSuccess || cudaHostGetDevicePointer(&cuda_ctx->host_flag_dev, ptr, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (ptr != nullptr) {
                (void) cudaFreeHost(ptr);
            }
            cuda_ctx->host_flag_failed = true;
            return 0;
        }
        memset(ptr, 0, 4096);
        cuda_ctx->host_flag = (volatile uint32_t *) ptr;
    }
    uint32_t ticket = cuda_ctx->host_flag_ticket + 1;
    if (ticket == 0) {
        ticket = 1; // the comparison is cyclic, 0 only marks "not supported"
    }
    ggml_cuda_host_wait_mutex.lock(); // until ggml_backend_cuda_flag_set, on the same thread
    // no fallback for GPUs without stream memory operations
    if (cuStreamWaitValue32((CUstream) cuda_ctx->stream(), (CUdeviceptr) cuda_ctx->host_flag_dev, ticket,
                CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS) {
        ggml_cuda_host_wait_mutex.unlock();
        GGML_LOG_WARN("%s: the device cannot wait on host memory, nothing is queued ahead\n", __func__);
        cuda_ctx->host_flag_failed = true;
        return 0;
    }
    cuda_ctx->host_flag_ticket = ticket;
    return ticket;
}

static void ggml_backend_cuda_flag_set(ggml_backend_t backend, uint32_t ticket) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *cuda_ctx->host_flag = ticket;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ggml_cuda_host_wait_mutex.unlock();
}

static ggml_backend_queue_ahead_i ggml_backend_cuda_queue_ahead = {
    /* .graph_ready = */ ggml_backend_cuda_queue_graph_ready,
    /* .copy_ready  = */ ggml_backend_cuda_queue_copy_ready,
    /* .flag_wait   = */ ggml_backend_cuda_flag_wait,
    /* .flag_set    = */ ggml_backend_cuda_flag_set,
};

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_chunked") == 0) {
        static ggml_backend_chunked_i chunked = {
            /* .chunk_size  = */ ggml_backend_cuda_chunk_size,
            /* .alloc       = */ ggml_backend_cuda_chunks_alloc,
            /* .alias       = */ ggml_backend_cuda_chunks_alias,
            /* .zero        = */ ggml_backend_cuda_chunks_zero,
            /* .synchronize = */ ggml_backend_cuda_chunks_synchronize,
        };
        return (void *)&chunked;
    }
    if (strcmp(name, "ggml_backend_cuda_buffer_alias") == 0) {
        return (void *)ggml_backend_cuda_buffer_alias;
    }
    if (strcmp(name, "ggml_backend_queue_ahead") == 0) {
        return (void *)&ggml_backend_cuda_queue_ahead;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_set_tensor_staged") == 0) {
        return (void *)ggml_backend_cuda_set_tensor_staged;
    }
    if (strcmp(name, "ggml_backend_flush_staged") == 0) {
        return (void *)ggml_backend_cuda_flush_staged;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_bridge_register") == 0) {
        return (void *)ggml_backend_cuda_expert_bridge_register;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_bridge_fetch_gate_up") == 0) {
        return (void *)ggml_backend_cuda_expert_bridge_fetch_gate_up;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_bridge_claim_gate_up") == 0) {
        return (void *)ggml_backend_cuda_expert_bridge_claim_gate_up;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            ggml_cuda_hold_bad_memory();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i, &dev_ctx->type);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
