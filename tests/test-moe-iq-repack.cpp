// the wider forms of IQ rows (iq-repack.h) and the one-token MoE pipeline that uses them, bit for bit against the stock code

#include "ggml-cpu.h"
#include "ggml.h"
#include "iq-repack.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static const std::array<ggml_type, 6> iq_types = {
    GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
};

// every bit pattern is a valid block, only the scale has to be a sane half float
static void fill_random_blocks(ggml_type type, void * data, size_t size, std::mt19937 & rng) {
    auto * p = (uint8_t *) data;
    for (size_t i = 0; i < size; ++i) {
        p[i] = (uint8_t) rng();
    }
    for (size_t i = 0; i < size; i += ggml_type_size(type)) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.001f*(float) (1 + rng() % 1000)*(rng() % 8 == 0 ? -1.0f : 1.0f));
        std::memcpy(p + i, &d, sizeof(d));
    }
}

static void test_rows(ggml_type type) {
    constexpr int n = 1024;
    if (ggml_iq_repack_row_size(type, n) == 0) {
        return; // not on this CPU
    }
    std::mt19937 rng(7);
    const auto * traits = ggml_get_type_traits_cpu(type);
    std::vector<uint8_t> row(ggml_row_size(type, n)), wide(ggml_iq_repack_row_size(type, n));
    std::vector<uint8_t> xq(ggml_row_size(traits->vec_dot_type, n));
    std::vector<float> x(n);
    for (int round = 0; round < 2000; ++round) {
        fill_random_blocks(type, row.data(), row.size(), rng);
        for (auto & v : x) {
            v = ((float) (rng() % 2001) - 1000.0f)*(round % 3 == 0 && rng() % 100 == 0 ? 1.0f : 0.01f);
        }
        ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(x.data(), xq.data(), n);
        ggml_iq_repack_row(type, row.data(), wide.data(), n);
        float a = 0.0f, b = 0.0f;
        traits->vec_dot(n, &a, 0, row.data(), 0, xq.data(), 0, 1);
        ggml_iq_repack_dot(type)(n, &b, wide.data(), xq.data());
        if (std::memcmp(&a, &b, sizeof(float)) != 0) {
            GGML_ABORT("%s: row differs in round %d: %.9g, stock %.9g", ggml_type_name(type), round, b, a);
        }
    }
}

static void test_pipeline(ggml_type type) {
    // the plan sizes the work memory by the number of experts, the pipeline needs some 7 KiB of it
    constexpr int n_embd = 512, n_ff = 256, n_expert = 64, n_used = 4;
    ggml_context * ctx = ggml_init({32*1024*1024, nullptr, false});
    std::mt19937 rng(11);

    auto * gate_up = ggml_new_tensor_3d(ctx, type, n_embd, 2*n_ff, n_expert);
    auto * down    = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, n_ff, n_embd, n_expert);
    auto * x       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1);
    auto * ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
    fill_random_blocks(type, gate_up->data, ggml_nbytes(gate_up), rng);
    std::vector<float> row(n_ff);
    for (int64_t r = 0; r < down->ne[1]*down->ne[2]; ++r) {
        for (auto & v : row) {
            v = (float) (rng() % 200)*0.001f - 0.1f;
        }
        ggml_get_type_traits_cpu(down->type)->from_float(row.data(), (char *) down->data + r*down->nb[1], n_ff);
    }

    // the SITU chain of build_moe_ffn
    auto * gu  = ggml_mul_mat_id(ctx, gate_up, x, ids);
    auto * g   = ggml_cont(ctx, ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0));
    auto * a   = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, g, 0.25f)), 4.0f);
    auto * act = ggml_mul(ctx, a, ggml_sigmoid(ctx, g));
    auto * u   = ggml_cont(ctx, ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff*gu->nb[0]));
    auto * b   = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 0.04f)), 25.0f);
    auto * res = ggml_mul_mat_id(ctx, down, ggml_mul(ctx, act, b), ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, res);

    std::vector<uint8_t> reference(ggml_nbytes(res));
    for (int round = 0; round < 6; ++round) {
        for (int i = 0; i < n_embd; ++i) {
            ((float *) x->data)[i] = ((float) (rng() % 2001) - 1000.0f)*0.002f;
        }
        for (int k = 0; k < n_used; ++k) {
            ((int32_t *) ids->data)[k] = (5*round + 17*k) % n_expert;
        }
        const auto compute = [&](int threads, bool repack) {
            ggml_cpu_moe_set_iq_repack(repack);
            auto plan = ggml_graph_plan(graph, threads, nullptr);
            std::vector<uint8_t> work(plan.work_size + 64);
            plan.work_data = (uint8_t *) ((uintptr_t(work.data()) + 63) & ~uintptr_t(63));
            std::memset(res->data, 0xff, ggml_nbytes(res));
            GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        };
        // one thread runs the plain nodes, the first runs with repacked rows race with their conversion
        for (const auto & [threads, repack] : {std::pair<int, bool>{1, false}, {4, false}, {2, true}, {8, true}, {8, true}, {8, true}}) {
            compute(threads, repack);
            if (threads == 1) {
                std::memcpy(reference.data(), res->data, reference.size());
            } else if (std::memcmp(reference.data(), res->data, reference.size()) != 0) {
                GGML_ABORT("%s: pipeline differs: round %d, %d threads, repack %d", ggml_type_name(type), round, threads, repack);
            }
        }
        if (round == 2 && ggml_iq_repack_row_size(type, n_embd) != 0) {
            // other weights at the same address: the copy still answers until it is freed
            ggml_cpu_moe_iq_repack_wait();
            fill_random_blocks(type, gate_up->data, ggml_nbytes(gate_up), rng);
            compute(8, true);
            GGML_ASSERT(std::memcmp(reference.data(), res->data, reference.size()) == 0);
            compute(8, false);
            GGML_ASSERT(std::memcmp(reference.data(), res->data, reference.size()) != 0);
            compute(8, true);
            ggml_cpu_moe_iq_repack_free(gate_up);
        }
    }
    // freed while the helper still converts
    ggml_cpu_moe_iq_repack_free(gate_up);
    ggml_free(ctx);
}

int main() {
#if defined(_WIN32)
    _putenv_s("GGML_CPU_MOE_PIPELINE", "1");
#else
    setenv("GGML_CPU_MOE_PIPELINE", "1", 1);
#endif
    ggml_cpu_init();
    for (const ggml_type type : iq_types) {
        test_rows(type);
        test_pipeline(type);
    }
    return 0;
}
