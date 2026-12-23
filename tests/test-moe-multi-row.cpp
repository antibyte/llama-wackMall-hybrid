#include "ggml-cpu.h"
#include "ggml.h"
#include "quants.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

static void test_type(enum ggml_type type) {
    constexpr int n = 512;
    constexpr int nrc = 4;

    const auto * traits = ggml_get_type_traits_cpu(type);
    const auto * q8_traits = ggml_get_type_traits_cpu(traits->vec_dot_type);
    GGML_ASSERT(traits->from_float != nullptr);
    GGML_ASSERT(traits->vec_dot != nullptr);
    GGML_ASSERT(q8_traits->from_float != nullptr);

    std::vector<float> weights(n);
    std::array<std::vector<float>, nrc> inputs;
    for (int i = 0; i < n; ++i) {
        weights[i] = 1.25f*std::sin(0.017f*i) - 0.75f*std::cos(0.031f*i);
        for (int r = 0; r < nrc; ++r) {
            inputs[r].resize(n);
            inputs[r][i] = std::sin((0.011f + 0.003f*r)*i) + 0.1f*r;
        }
    }

    const size_t weight_bytes = ggml_row_size(type, n);
    const size_t input_bytes = ggml_row_size(traits->vec_dot_type, n);
    std::vector<uint8_t> weight_q(weight_bytes);
    std::vector<uint8_t> input_q(nrc*input_bytes);
    traits->from_float(weights.data(), weight_q.data(), n);
    for (int r = 0; r < nrc; ++r) {
        q8_traits->from_float(inputs[r].data(), input_q.data() + r*input_bytes, n);
    }

    std::array<float, nrc> reference{};
    std::array<float, nrc> combined{};
    for (int r = 0; r < nrc; ++r) {
        traits->vec_dot(n, &reference[r], 0, weight_q.data(), 0,
                input_q.data() + r*input_bytes, 0, 1);
    }
    traits->vec_dot(n, combined.data(), sizeof(float), weight_q.data(), 0,
            input_q.data(), input_bytes, nrc);
    GGML_ASSERT(std::memcmp(reference.data(), combined.data(), sizeof(reference)) == 0);
}

// the vectorized kernels against a dot product of the dequantized values, and the input quantization against the reference
static void test_random(enum ggml_type type) {
    constexpr int n = 1024;
    constexpr int nrc = 2;
    const auto * traits = ggml_get_type_traits_cpu(type);
    const auto * q8_traits = ggml_get_type_traits_cpu(traits->vec_dot_type);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    const size_t input_bytes = ggml_row_size(traits->vec_dot_type, n);
    for (int round = 0; round < 40; ++round) {
        std::vector<float> weights(n), dequantized(n), input(nrc*n);
        for (auto & v : weights) {
            v = normal(rng)*0.05f;
        }
        for (int i = 0; i < nrc*n; ++i) {
            input[i] = normal(rng)*(i % 97 == round % 97 ? 20.0f : 1.0f);
        }
        if (round % 5 == 0) {
            std::fill(input.begin() + 256, input.begin() + 512, 0.0f);
            input[600] = 50.0f;
            input[700] = -50.0f;
        }
        std::vector<uint8_t> weight_q(ggml_row_size(type, n));
        std::vector<uint8_t> input_q(nrc*input_bytes), input_ref(nrc*input_bytes);
        traits->from_float(weights.data(), weight_q.data(), n);
        for (int r = 0; r < nrc; ++r) {
            q8_traits->from_float(input.data() + r*n, input_q.data() + r*input_bytes, n);
            quantize_row_q8_K_ref(input.data() + r*n, (block_q8_K *) (input_ref.data() + r*input_bytes), n);
        }
        GGML_ASSERT(input_q == input_ref);

        std::array<float, nrc> result{};
        traits->vec_dot(n, result.data(), sizeof(float), weight_q.data(), 0, input_q.data(), input_bytes, nrc);
        ggml_get_type_traits(type)->to_float(weight_q.data(), dequantized.data(), n);
        for (int r = 0; r < nrc; ++r) {
            const auto * q8 = (const block_q8_K *) (input_q.data() + r*input_bytes);
            double sum = 0.0;
            double norm = 0.0;
            for (int i = 0; i < n; ++i) {
                const double v = (double) dequantized[i]*q8[i/QK_K].d*q8[i/QK_K].qs[i%QK_K];
                sum += v;
                norm += std::fabs(v);
            }
            if (std::fabs(result[r] - sum) > 1e-5*norm) {
                GGML_ABORT("vec_dot differs: type=%d column=%d got %g expected %g", (int) type, r, result[r], sum);
            }
        }
    }
}

static void test_q4_gate_up_pair() {
    constexpr int n = 2048;
    const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    const auto * q8_traits = ggml_get_type_traits_cpu(traits->vec_dot_type);
    std::vector<float> gate(n);
    std::vector<float> up(n);
    std::vector<float> input(n);
    for (int i = 0; i < n; ++i) {
        gate[i] = 1.25f*std::sin(0.017f*i) - 0.75f*std::cos(0.031f*i);
        up[i] = 0.85f*std::sin(0.023f*i) + 0.35f*std::cos(0.019f*i);
        input[i] = std::sin(0.011f*i) + 0.125f*std::cos(0.007f*i);
    }

    const size_t weight_bytes = ggml_row_size(GGML_TYPE_Q4_K, n);
    const size_t input_bytes = ggml_row_size(traits->vec_dot_type, n);
    std::vector<uint8_t> gate_q(weight_bytes);
    std::vector<uint8_t> up_q(weight_bytes);
    std::vector<uint8_t> input_q(input_bytes);
    traits->from_float(gate.data(), gate_q.data(), n);
    traits->from_float(up.data(), up_q.data(), n);
    q8_traits->from_float(input.data(), input_q.data(), n);

    float gate_reference = 0.0f;
    float up_reference = 0.0f;
    float gate_pair = 0.0f;
    float up_pair = 0.0f;
    traits->vec_dot(n, &gate_reference, 0, gate_q.data(), 0, input_q.data(), 0, 1);
    traits->vec_dot(n, &up_reference, 0, up_q.data(), 0, input_q.data(), 0, 1);
    ggml_vec_dot_q4_K_q8_K_pair(n, &gate_pair, &up_pair,
            gate_q.data(), up_q.data(), input_q.data());
    GGML_ASSERT(std::memcmp(&gate_reference, &gate_pair, sizeof(float)) == 0);
    GGML_ASSERT(std::memcmp(&up_reference, &up_pair, sizeof(float)) == 0);

    ggml_cpu_moe_set_fused_gate_up(true);
    GGML_ASSERT(ggml_cpu_moe_get_fused_gate_up());
    ggml_cpu_moe_set_fused_gate_up(false);
    GGML_ASSERT(!ggml_cpu_moe_get_fused_gate_up());
}

static void fill_moe_weight(ggml_tensor * tensor, int salt) {
    const auto * traits = ggml_get_type_traits_cpu(tensor->type);
    GGML_ASSERT(traits->from_float != nullptr);
    // a row only depends on its phase, so each of the 101 rows is quantized once
    std::array<std::vector<uint8_t>, 101> rows;
    std::vector<float> row(tensor->ne[0]);
    for (int64_t e = 0; e < tensor->ne[2]; ++e) {
        for (int64_t r = 0; r < tensor->ne[1]; ++r) {
            const int phase = int((r*3 + e*7 + salt*11) % 101);
            if (rows[phase].empty()) {
                for (int64_t i = 0; i < tensor->ne[0]; ++i) {
                    row[i] = float((i*17 + phase) % 101 - 50)*0.003f;
                }
                rows[phase].resize(tensor->nb[1]);
                traits->from_float(row.data(), rows[phase].data(), tensor->ne[0]);
            }
            std::memcpy((char *) tensor->data + e*tensor->nb[2] + r*tensor->nb[1], rows[phase].data(), tensor->nb[1]);
        }
    }
}

static void test_rows4(enum ggml_type type) {
    constexpr int n = 512;
    constexpr int rows = 8;
    const auto * traits = ggml_get_type_traits_cpu(type);
    const auto * q8_traits = ggml_get_type_traits_cpu(traits->vec_dot_type);
    std::vector<float> weights(rows*n);
    std::vector<float> input(n);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) {
            weights[r*n + i] = 0.017f*(r + 1)*std::sin(0.013f*i + 0.2f*r) - 0.004f*i;
        }
    }
    for (int i = 0; i < n; ++i) {
        input[i] = std::sin(0.011f*i) + 0.125f*std::cos(0.007f*i);
    }

    const size_t row_bytes = ggml_row_size(type, n);
    const size_t input_bytes = ggml_row_size(traits->vec_dot_type, n);
    std::vector<uint8_t> weight_q(rows*row_bytes);
    std::vector<uint8_t> input_q(input_bytes);
    for (int r = 0; r < rows; ++r) {
        traits->from_float(weights.data() + r*n, weight_q.data() + r*row_bytes, n);
    }
    q8_traits->from_float(input.data(), input_q.data(), n);

    for (int base = 0; base + 4 <= rows; ++base) {
        std::array<float, 4> reference{};
        std::array<float, 4> combined{};
        for (int r = 0; r < 4; ++r) {
            traits->vec_dot(n, &reference[r], 0, weight_q.data() + (base + r)*row_bytes, 0, input_q.data(), 0, 1);
        }
        if (type == GGML_TYPE_Q4_K) {
            ggml_vec_dot_q4_K_q8_K_rows4(n, combined.data(), weight_q.data() + base*row_bytes, row_bytes, input_q.data());
        } else {
            ggml_vec_dot_q6_K_q8_K_rows4(n, combined.data(), weight_q.data() + base*row_bytes, row_bytes, input_q.data());
        }
        GGML_ASSERT(std::memcmp(reference.data(), combined.data(), sizeof(reference)) == 0);
    }
}

static void test_moe_cold(int n_tokens, int mask_mode, bool optimized, enum ggml_type down_type, int tail_rank = 0,
        enum ggml_type gate_type = GGML_TYPE_Q4_K) {
    constexpr int n_embd = 512;
    constexpr int n_ff = 512;
    constexpr int n_out = 256;
    constexpr int n_expert = 4;
    constexpr int n_ids = 2;
    ggml_init_params params = {8*1024*1024, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    auto * gate = ggml_new_tensor_3d(ctx, gate_type, n_embd, n_ff, n_expert);
    auto * up = ggml_new_tensor_3d(ctx, gate_type, n_embd, n_ff, n_expert);
    auto * down = ggml_new_tensor_3d(ctx, down_type, n_ff, n_out, n_expert);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert);
    auto * counts = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert + 1);
    fill_moe_weight(gate, 1);
    fill_moe_weight(up, 2);
    fill_moe_weight(down, 3);

    std::array<int32_t, n_expert + 1> expected_counts{};
    std::array<bool, n_expert> selected{};
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < n_embd; ++i) {
            ((float *) x->data)[t*n_embd + i] = float((i*13 + t*19) % 127 - 63)*0.01f;
        }
        for (int k = 0; k < n_ids; ++k) {
            const int e = (t/2 + k) % n_expert;
            ((int32_t *) ids->data)[t*n_ids + k] = e;
            selected[e] |= tail_rank == 0 || k < tail_rank;
            ++expected_counts[e];
            ++expected_counts[n_expert];
        }
    }
    for (int e = 0; e < n_expert; ++e) {
        ((int32_t *) mask->data)[e] = mask_mode == 0 ? 1 : mask_mode == 1 ? e % 2 : 0;
    }

    auto * result = ggml_moe_cold(ctx, gate, up, down, x, ids, mask, counts, nullptr, nullptr, nullptr);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_cpu_moe_set_reuse_rows(optimized);
    ggml_cpu_moe_set_multi_row(optimized);
    ggml_cpu_moe_set_fused_gate_up(optimized);
    ggml_cpu_moe_set_tail_skip(tail_rank);

    std::vector<uint8_t> reference(ggml_nbytes(result));
    for (int run = 0; run < 7; ++run) {
        // the expert pipeline must give the same bits as the phases with barriers
        const int threads = std::array<int, 7>{1, 2, 4, 8, 2, 4, 8}[run];
        const bool pipeline = run >= 4;
        ggml_cpu_moe_set_expert_pipeline(pipeline);
        auto plan = ggml_graph_plan(graph, threads, nullptr);
        GGML_ASSERT(plan.n_threads == threads);
        std::vector<uint8_t> work(plan.work_size + 64);
        plan.work_data = (uint8_t *) ((uintptr_t(work.data()) + 63) & ~uintptr_t(63));
        std::memset(counts->data, 0, ggml_nbytes(counts));
        std::memset(result->data, 0xff, ggml_nbytes(result));
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(std::memcmp(counts->data, expected_counts.data(), ggml_nbytes(counts)) == 0);
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < n_ids; ++k) {
                const int e = ((int32_t *) ids->data)[t*n_ids + k];
                const auto * column = (const float *) ((const char *) result->data + t*result->nb[2] + k*result->nb[1]);
                const bool computed = selected[e] && ((int32_t *) mask->data)[e] != 0;
                bool nonzero = false;
                for (int i = 0; i < n_out; ++i) {
                    GGML_ASSERT(std::isfinite(column[i]));
                    nonzero |= column[i] != 0.0f;
                }
                GGML_ASSERT(computed == nonzero);
            }
        }
        if (run == 0) {
            std::memcpy(reference.data(), result->data, reference.size());
        } else if (std::memcmp(reference.data(), result->data, reference.size()) != 0) {
            GGML_ABORT("MOE_COLD output differs: tokens=%d mask=%d optimized=%d threads=%d down=%d pipeline=%d",
                    n_tokens, mask_mode, optimized, threads, (int) down_type, pipeline);
        }
    }
    ggml_cpu_moe_set_tail_skip(0);
    ggml_cpu_moe_set_expert_pipeline(false);
    ggml_free(ctx);
}

// MOE_COLD against a scalar reference on dequantized weights: gate and up may differ in type
// (same vec_dot_type), and the SwiGLU limit clamps up to [-limit, limit] and silu(gate) to <= limit.
static void test_moe_cold_ref(enum ggml_type up_type, float limit, bool optimized) {
    constexpr int n_embd = 512;
    constexpr int n_ff = 512;
    constexpr int n_out = 256;
    constexpr int n_expert = 4;
    constexpr int n_ids = 2;
    constexpr int n_tokens = 3;
    ggml_init_params params = {8*1024*1024, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, n_embd, n_ff, n_expert);
    auto * up = ggml_new_tensor_3d(ctx, up_type, n_embd, n_ff, n_expert);
    auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q6_K, n_ff, n_out, n_expert);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert);
    fill_moe_weight(gate, 1);
    fill_moe_weight(up, 2);
    fill_moe_weight(down, 3);
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < n_embd; ++i) {
            ((float *) x->data)[t*n_embd + i] = float((i*13 + t*19) % 127 - 63)*0.01f;
        }
        for (int k = 0; k < n_ids; ++k) {
            ((int32_t *) ids->data)[t*n_ids + k] = (t + k) % n_expert;
        }
    }
    for (int e = 0; e < n_expert; ++e) {
        ((int32_t *) mask->data)[e] = 1;
    }

    auto * result = ggml_moe_cold(ctx, gate, up, down, x, ids, mask, nullptr, nullptr, nullptr, nullptr);
    if (limit > 0.0f) {
        ggml_moe_cold_set_swiglu_limit(result, limit);
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_cpu_moe_set_reuse_rows(optimized);
    ggml_cpu_moe_set_multi_row(optimized);
    ggml_cpu_moe_set_fused_gate_up(optimized);
    auto plan = ggml_graph_plan(graph, 4, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = (uint8_t *) ((uintptr_t(work.data()) + 63) & ~uintptr_t(63));
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);

    auto dequant = [](const ggml_tensor * w, int e, int r, std::vector<float> & row) {
        row.resize(w->ne[0]);
        ggml_get_type_traits(w->type)->to_float((const char *) w->data + e*w->nb[2] + r*w->nb[1], row.data(), w->ne[0]);
    };
    std::vector<float> row, act(n_ff);
    double err2 = 0.0, ref2 = 0.0;
    int clamped = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const float * xt = (const float *) x->data + t*n_embd;
        for (int k = 0; k < n_ids; ++k) {
            const int e = ((int32_t *) ids->data)[t*n_ids + k];
            for (int i = 0; i < n_ff; ++i) {
                double g = 0.0, u = 0.0;
                dequant(gate, e, i, row);
                for (int j = 0; j < n_embd; ++j) g += row[j]*xt[j];
                dequant(up, e, i, row);
                for (int j = 0; j < n_embd; ++j) u += row[j]*xt[j];
                double sg = g/(1.0 + std::exp(-g));
                if (limit > 0.0f) {
                    clamped += sg > limit || std::fabs(u) > limit;
                    sg = std::min(sg, (double) limit);
                    u = std::min(std::max(u, (double) -limit), (double) limit);
                }
                act[i] = float(sg*u);
            }
            const auto * column = (const float *) ((const char *) result->data + t*result->nb[2] + k*result->nb[1]);
            for (int o = 0; o < n_out; ++o) {
                double r = 0.0;
                dequant(down, e, o, row);
                for (int i = 0; i < n_ff; ++i) r += row[i]*act[i];
                err2 += (column[o] - r)*(column[o] - r);
                ref2 += r*r;
            }
        }
    }
    const double rel = std::sqrt(err2/std::max(ref2, 1e-30));
    if (rel > 0.03 || (limit > 0.0f && clamped == 0)) {
        GGML_ABORT("MOE_COLD reference mismatch: up=%d limit=%g optimized=%d rel=%g clamped=%d", (int) up_type, limit, optimized, rel, clamped);
    }
    ggml_free(ctx);
}

// experts without a gate (NemoChonk): the cold op against mul_mat_id nodes with the same activation
static void test_moe_cold_no_gate(int n_tokens, float limit, bool optimized, bool pipeline, enum ggml_type up_type, enum ggml_type down_type) {
    constexpr int n_embd = 768;
    constexpr int n_ff = 1024;
    constexpr int n_expert = 6;
    constexpr int n_ids = 3;
    ggml_init_params params = {64*1024*1024, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    auto * up   = ggml_new_tensor_3d(ctx, up_type, n_embd, n_ff, n_expert);
    auto * down = ggml_new_tensor_3d(ctx, down_type, n_ff, n_embd, n_expert);
    auto * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    auto * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert);
    fill_moe_weight(up, 2);
    fill_moe_weight(down, 3);
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < n_embd; ++i) {
            ((float *) x->data)[t*n_embd + i] = float((i*13 + t*19) % 127 - 63)*0.4f;
        }
        for (int k = 0; k < n_ids; ++k) {
            ((int32_t *) ids->data)[t*n_ids + k] = (t + 2*k) % n_expert;
        }
    }
    for (int e = 0; e < n_expert; ++e) {
        ((int32_t *) mask->data)[e] = e != 1; // expert 1 is computed elsewhere
    }

    auto * cold = ggml_moe_cold(ctx, up, up, down, x, ids, mask, nullptr, nullptr, nullptr, nullptr);
    ggml_moe_cold_set_act(cold, GGML_MOE_COLD_ACT_RELU_SQR, limit, 0.0f, nullptr);

    auto * u = ggml_mul_mat_id(ctx, up, x, ids);
    auto * a = u;
    if (limit > 0.0f) {
        a = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, a, 1.0f/limit)), limit);
    }
    a = ggml_sqr(ctx, ggml_relu(ctx, a));
    auto * ref = ggml_mul_mat_id(ctx, down, a, ids);

    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, cold);
    ggml_build_forward_expand(graph, ref);
    ggml_cpu_moe_set_reuse_rows(optimized);
    ggml_cpu_moe_set_multi_row(optimized);
    ggml_cpu_moe_set_fused_gate_up(optimized);
    ggml_cpu_moe_set_parallel_activation(optimized);
    ggml_cpu_moe_set_expert_pipeline(pipeline);
    auto plan = ggml_graph_plan(graph, 4, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = (uint8_t *) ((uintptr_t(work.data()) + 63) & ~uintptr_t(63));
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);

    float peak = 0.0f;
    for (int64_t i = 0; i < ggml_nelements(u); ++i) {
        peak = std::max(peak, ((const float *) u->data)[i]);
    }
    double err2 = 0.0, ref2 = 0.0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < n_ids; ++k) {
            const bool hot = ((int32_t *) ids->data)[t*n_ids + k] == 1;
            const auto * c = (const float *) ((const char *) cold->data + t*cold->nb[2] + k*cold->nb[1]);
            const auto * r = (const float *) ((const char *) ref->data + t*ref->nb[2] + k*ref->nb[1]);
            for (int o = 0; o < n_embd; ++o) {
                const double want = hot ? 0.0 : r[o];
                err2 += (c[o] - want)*(c[o] - want);
                ref2 += want*want;
            }
        }
    }
    const double rel = std::sqrt(err2/std::max(ref2, 1e-30));
    if (!(rel < 2e-3) || ref2 == 0.0 || peak <= 0.0f) {
        GGML_ABORT("MOE_COLD without a gate: tokens=%d limit=%g optimized=%d pipeline=%d up=%s down=%s rel=%g peak=%g",
                n_tokens, limit, optimized, pipeline, ggml_type_name(up_type), ggml_type_name(down_type), rel, peak);
    }
    ggml_cpu_moe_set_parallel_activation(false);
    ggml_cpu_moe_set_expert_pipeline(false);
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();
    if (ggml_cpu_has_avx2()) {
        for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
            test_type(type);
            test_random(type);
        }
        test_q4_gate_up_pair();
        test_rows4(GGML_TYPE_Q4_K);
        test_rows4(GGML_TYPE_Q6_K);
    }
    for (bool optimized : {false, true}) {
        if (optimized && !ggml_cpu_has_avx2()) {
            continue;
        }
        for (int n_tokens : {1, 2, 3, 9}) {
            for (int mask_mode : {0, 1, 2}) {
                test_moe_cold(n_tokens, mask_mode, optimized, GGML_TYPE_Q5_K);
            }
        }
        test_moe_cold(3, 0, optimized, GGML_TYPE_Q5_K, 1);
        test_moe_cold(1, 0, optimized, GGML_TYPE_Q4_K);
        test_moe_cold(1, 0, optimized, GGML_TYPE_Q6_K);
        for (auto type : {GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            for (int n_tokens : {1, 2, 9}) {
                test_moe_cold(n_tokens, 0, optimized, GGML_TYPE_Q6_K, 0, type);
            }
        }
        for (bool pipeline : {false, true}) {
            for (int n_tokens : {1, 2, 9}) {
                for (float limit : {0.0f, 16.0f}) {
                    test_moe_cold_no_gate(n_tokens, limit, optimized, pipeline, GGML_TYPE_MXFP4, GGML_TYPE_MXFP4);
                    test_moe_cold_no_gate(n_tokens, limit, optimized, pipeline, GGML_TYPE_MXFP4, GGML_TYPE_Q6_K);
                    test_moe_cold_no_gate(n_tokens, limit, optimized, pipeline, GGML_TYPE_Q4_K,  GGML_TYPE_Q4_K);
                }
            }
        }
        test_moe_cold_ref(GGML_TYPE_Q4_K, 0.0f, optimized);
        test_moe_cold_ref(GGML_TYPE_Q6_K, 0.0f, optimized);
        test_moe_cold_ref(GGML_TYPE_Q4_K, 0.05f, optimized);
        test_moe_cold_ref(GGML_TYPE_Q6_K, 0.05f, optimized);
    }
    return 0;
}
