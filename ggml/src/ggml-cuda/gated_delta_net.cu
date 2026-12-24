#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"
#include "graph-fusion.cuh"

#include <cstdlib>
#include <type_traits>

// Tree-mode parent index sentinel: parent before the block (root of DFS tree).
#define GGML_GDN_TREE_ROOT_PARENT (-1)

// Hybrid AR path: keep_rs_t writes K rolling snapshots.
// Tree path: TREE_MODE reloads state from per-token intermediates at branch points.
// L2NORM: q and k are the raw l2_norm inputs, normalized here (same reduction order as l2_norm_f32).
// state_ids != nullptr: curr_state holds cache rows, sequence s reads row state_ids[s] (folded get_rows).
// g_a != nullptr (KDA): g holds the raw gate, the kernel applies g_scale * sigmoid(g * g_a[head]) (folded mul, sigmoid, scale).
// beta_sigmoid: beta holds the raw value, the kernel applies the sigmoid.
template <int S_v, bool KDA, bool keep_rs_t, bool TREE_MODE, bool L2NORM>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     const int *   parent_ids, // TREE_MODE only
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const int32_t * state_ids,
                                     int64_t       state_row_stride,
                                     float         q_eps,
                                     float         k_eps,
                                     const float * g_a,
                                     float         g_scale,
                                     int           beta_sigmoid) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    // TREE_MODE intermediate region: after attn + final state in dst
    float * inter_base = nullptr;
    if constexpr (TREE_MODE) {
        const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
        const int64_t final_state_elems = S_v * S_v * H * n_seqs;
        float * inter_states = dst + attn_score_elems + final_state_elems;
        inter_base = inter_states + (sequence * n_tokens * H + h_idx) * S_v * S_v;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];

    ggml_cuda_pdl_sync();
    const int64_t state_in_offset = (state_ids != nullptr ? (int64_t) state_ids[sequence] * state_row_stride : sequence * H * S_v * S_v)
                                  + h_idx * S_v * S_v;
    curr_state += state_in_offset + col * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    const int * parent_ids_seq = nullptr;
    if constexpr (TREE_MODE) {
        parent_ids_seq = parent_ids + sequence * n_tokens;
    }

    for (int t = 0; t < n_tokens; t++) {
        if constexpr (TREE_MODE) {
            if (t > 0) {
                const int parent_t = parent_ids_seq[t];
                if (parent_t == GGML_GDN_TREE_ROOT_PARENT || parent_t < 0 || parent_t >= t) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        const int i = r * warp_size + lane;
                        s_shard[r] = curr_state[i];
                    }
                } else if (parent_t != t - 1) {
                    const float * parent_base = inter_base + (int64_t) parent_t * H * S_v * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        const int i = r * warp_size + lane;
                        s_shard[r] = parent_base[col * S_v + i];
                    }
                }
            }
        }

        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;
        if (beta_sigmoid) {
            beta_val = 1.0f / (1.0f + expf(-beta_val));
        }

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (L2NORM) {
            float sum_q = 0.0f;
            float sum_k = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                sum_q += q_reg[r] * q_reg[r];
                sum_k += k_reg[r] * k_reg[r];
            }
            sum_q = warp_reduce_sum<warp_size>(sum_q);
            sum_k = warp_reduce_sum<warp_size>(sum_k);
            const float scale_q = rsqrtf(fmaxf(sum_q, q_eps * q_eps));
            const float scale_k = rsqrtf(fmaxf(sum_k, k_eps * k_eps));
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                q_reg[r] = scale_q * q_reg[r];
                k_reg[r] = scale_k * k_reg[r];
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }
            float attn_col = warp_reduce_sum<warp_size>(attn_partial);
            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // gate of element i; with g_a the folded mul, sigmoid and scale, written as their own kernels compute them
            const auto gate_at = [&](const int i) {
                float g_val = g_t[i];
                if (g_a != nullptr) {
                    const float g_mul = g_val * g_a[h_idx];
                    g_val = g_scale * (1.0f / (1.0f + expf(-g_mul)));
                }
                return g_val;
            };
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += expf(gate_at(i)) * s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);
            float delta_col = (v_t[col] - kv_col) * beta_val;
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = expf(gate_at(i)) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }
            float attn_col = warp_reduce_sum<warp_size>(attn_partial);
            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (TREE_MODE) {
            // Write intermediate state for this token (tree branch reloads).
            float * inter_t = inter_base + (int64_t) t * H * S_v * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                inter_t[col * S_v + i] = s_shard[r];
            }
        } else if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state_out = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state_out[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (TREE_MODE) {
        // Final state = last token intermediate
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    } else if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// The chain op with four state columns per warp (as upstream): eight lanes share a column, so a sum takes three shuffles
// for four columns instead of five for one. The lanes read their part of q, k and the column as float4.
// S_v may be smaller than S_k. out_stride n: only the output of every n-th step is computed, nobody reads the others.
// qk_magic: number of q and k heads, or with interleaved the number of v heads that share one.
template <int S_k, bool KDA, bool keep_rs_t, bool L2NORM>
__global__ void __launch_bounds__(128, 2)
gated_delta_net_seg_cuda(const float * q,
                         const float * k,
                         const float * v,
                         const float * g,
                         const float * beta,
                         const float * curr_state,
                         float *       dst,
                         float *       state,
                         int64_t       S_v,
                         int64_t       H,
                         int64_t       n_tokens,
                         int64_t       sq1,
                         int64_t       sq2,
                         int64_t       sq3,
                         int64_t       sv1,
                         int64_t       sv2,
                         int64_t       sv3,
                         int64_t       sb1,
                         int64_t       sb2,
                         int64_t       sb3,
                         const uint3   qk_magic,
                         bool          interleaved,
                         const uint3   rq3_magic,
                         float         scale,
                         int64_t       state_slot_stride,
                         int           K,
                         int           out_stride,
                         const int32_t * state_ids,
                         int64_t       state_row_stride,
                         float         q_eps,
                         float         k_eps,
                         const float * g_a,
                         float         g_scale,
                         int           beta_sigmoid) {
    constexpr int cols_per_warp = 4;
    constexpr int lanes         = 32/cols_per_warp;
    constexpr int rows          = S_k/lanes;
    static_assert(S_k % (4*lanes) == 0, "each lane reads whole float4");

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      seg      = threadIdx.x / lanes;
    const int      lane     = threadIdx.x % lanes;
    const int      col      = (blockIdx.z*blockDim.y + threadIdx.y)*cols_per_warp + seg;

    const uint32_t iq1 = interleaved ? fastdiv(h_idx, qk_magic) : fastmodulo(h_idx, qk_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const auto load = [&](float * reg, const float * row) {
        const float4 * p = (const float4 *) row + lane*(rows/4);
#pragma unroll
        for (int r = 0; r < rows/4; r++) {
            const float4 x = p[r];
            reg[4*r + 0] = x.x;
            reg[4*r + 1] = x.y;
            reg[4*r + 2] = x.z;
            reg[4*r + 3] = x.w;
        }
    };
    const auto store = [&](float * row, const float * reg) {
        float4 * p = (float4 *) row + lane*(rows/4);
#pragma unroll
        for (int r = 0; r < rows/4; r++) {
            p[r] = make_float4(reg[4*r + 0], reg[4*r + 1], reg[4*r + 2], reg[4*r + 3]);
        }
    };
    const auto l2_scale = [&](const float * reg, const float eps) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < rows; r++) {
            sum += reg[r]*reg[r];
        }
        return rsqrtf(fmaxf(warp_reduce_sum<lanes>(sum), eps*eps));
    };

    ggml_cuda_pdl_sync();

    const int64_t col_offset = h_idx*S_k*S_v + col*S_k;
    float s_shard[rows];
    load(s_shard, curr_state + (state_ids != nullptr ? (int64_t) state_ids[sequence]*state_row_stride : sequence*H*S_k*S_v) + col_offset);
    state += sequence*H*S_k*S_v + col_offset;

    const float * q_t    = q + iq3*sq3 + iq1*sq1;
    const float * k_t    = k + iq3*sq3 + iq1*sq1;
    const float * v_t    = v + sequence*sv3 + h_idx*sv1 + col;
    const float * beta_t = beta + sequence*sb3 + h_idx*sb1;
    const float * g_t    = g + (sequence*sb3 + h_idx*sb1)*(KDA ? S_k : 1);
    float *       out_t  = dst + (sequence*n_tokens*H + h_idx)*S_v + col;

    int until_out = out_stride;

    for (int t = 0; t < n_tokens; t++) {
        float beta_val = *beta_t;
        if (beta_sigmoid) {
            beta_val = 1.0f / (1.0f + expf(-beta_val));
        }

        float k_reg[rows];
        load(k_reg, k_t);
        if constexpr (L2NORM) {
            const float scale_k = l2_scale(k_reg, k_eps);
#pragma unroll
            for (int r = 0; r < rows; r++) {
                k_reg[r] = scale_k*k_reg[r];
            }
        }

        float kv_shard = 0.0f;
        if constexpr (KDA) {
            float g_reg[rows];
            load(g_reg, g_t);
#pragma unroll
            for (int r = 0; r < rows; r++) {
                float g_val = g_reg[r];
                if (g_a != nullptr) {
                    const float g_mul = g_val*g_a[h_idx];
                    g_val = g_scale*(1.0f / (1.0f + expf(-g_mul)));
                }
                s_shard[r] = expf(g_val)*s_shard[r];
                kv_shard  += s_shard[r]*k_reg[r];
            }
        } else {
            const float g_val = expf(*g_t);
#pragma unroll
            for (int r = 0; r < rows; r++) {
                s_shard[r] = g_val*s_shard[r];
                kv_shard  += s_shard[r]*k_reg[r];
            }
        }
        const float delta = (*v_t - warp_reduce_sum<lanes>(kv_shard))*beta_val;
#pragma unroll
        for (int r = 0; r < rows; r++) {
            s_shard[r] += k_reg[r]*delta;
        }

        if (--until_out == 0) {
            until_out = out_stride;

            float q_reg[rows];
            load(q_reg, q_t);
            float scale_q = 1.0f;
            if constexpr (L2NORM) {
                scale_q = l2_scale(q_reg, q_eps);
            }
            float attn = 0.0f;
#pragma unroll
            for (int r = 0; r < rows; r++) {
                attn += s_shard[r]*(L2NORM ? scale_q*q_reg[r] : q_reg[r]);
            }
            attn = warp_reduce_sum<lanes>(attn);
            if (lane == 0) {
                *out_t = attn*scale;
            }
        }

        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot < K) {
                store(state + target_slot*state_slot_stride, s_shard);
            }
        }

        q_t    += sq2;
        k_t    += sq2;
        v_t    += sv2;
        beta_t += sb2;
        g_t    += sb2*(KDA ? S_k : 1);
        out_t  += S_v*H;
    }

    if constexpr (!keep_rs_t) {
        store(state, s_shard);
    }
}

// One token of a delta product layer (ggml_cuda_gdn_step): gated_delta_net_seg_cuda with the nodes between the projections
// and the op folded in. Same arithmetic as their kernels: rms_norm_f32 and scale_f32 for q and k (a warp sums up 32 values
// per warp of the norm kernel), softplus, sigmoid and the element-wise ops.
template <int S_k>
__global__ void __launch_bounds__(128, 2)
gated_delta_net_step_cuda(const ggml_cuda_gdn_step in,
                          const float *   curr_state,
                          const int32_t * state_ids,
                          int64_t         state_row_stride,
                          float *         dst,
                          float *         state,
                          int             S_v,
                          int             H,
                          int             steps,
                          int             heads_k,
                          const uint3     qk_magic,
                          bool            interleaved,
                          float           scale) {
    constexpr int cols_per_warp = 4;
    constexpr int lanes         = 32/cols_per_warp;
    constexpr int rows          = S_k/lanes;
    static_assert(S_k == 64 || S_k == 128, "the sum in rms_scale is written for two or four warps of the norm kernel");

    const int tid   = threadIdx.x;
    const int h_idx = blockIdx.x;
    const int lane  = tid % lanes;
    const int col   = (blockIdx.z*blockDim.y + threadIdx.y)*cols_per_warp + tid/lanes;
    const int h_k   = interleaved ? fastdiv(h_idx, qk_magic) : fastmodulo(h_idx, qk_magic);

    const auto load = [&](float * reg, const float * row) {
        const float4 * p = (const float4 *) row + lane*(rows/4);
#pragma unroll
        for (int r = 0; r < rows/4; r++) {
            const float4 x = p[r];
            reg[4*r + 0] = x.x;
            reg[4*r + 1] = x.y;
            reg[4*r + 2] = x.z;
            reg[4*r + 3] = x.w;
        }
    };
    const auto rms_scale = [&](const float * row, const float eps) {
        float sums[S_k/32];
#pragma unroll
        for (int i = 0; i < S_k/32; i++) {
            const float x = row[32*i + tid];
            sums[i] = warp_reduce_sum<32>(x*x);
        }
        const float sum = S_k == 64 ? sums[0] + sums[1] : (sums[0] + sums[2 % (S_k/32)]) + (sums[1] + sums[3 % (S_k/32)]);
        return rsqrtf(sum / S_k + eps);
    };

    ggml_cuda_pdl_sync();

    const int64_t col_offset = ((int64_t) h_idx*S_v + col)*S_k;
    float s_shard[rows];
    load(s_shard, curr_state + (state_ids != nullptr ? (int64_t) state_ids[0]*state_row_stride : 0) + col_offset);

    const float * k_t = in.k + (int64_t) h_k*S_k;
    const float * v_t = in.v + (int64_t) h_idx*S_v + col;
    for (int t = 0; t < steps; t++) {
        const float beta_val = 1.0f / (1.0f + expf(-in.beta[t*H + h_idx]));

        const float k_rms = rms_scale(k_t, in.k_eps);
        float k_reg[rows];
        load(k_reg, k_t);
#pragma unroll
        for (int r = 0; r < rows; r++) {
            k_reg[r] = __fmul_rn(in.k_scale, __fmul_rn(k_rms, k_reg[r]));
        }

        float g_val = 1.0f; // later steps have a decay of exp(0)
        if (t == 0) {
            const float x = in.g[h_idx] + in.g_bias[h_idx];
            g_val = expf(__fmul_rn((x > 20.0f) ? x : logf(1.0f + expf(x)), in.g_a[h_idx]));
        }
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows; r++) {
            s_shard[r] = g_val*s_shard[r];
            kv_shard  += s_shard[r]*k_reg[r];
        }
        const float delta = (*v_t - warp_reduce_sum<lanes>(kv_shard))*beta_val;
#pragma unroll
        for (int r = 0; r < rows; r++) {
            s_shard[r] += k_reg[r]*delta;
        }
        k_t += (int64_t) heads_k*S_k;
        v_t += (int64_t) H*S_v;
    }

    const float * q     = in.q + (int64_t) h_k*S_k;
    const float   q_rms = rms_scale(q, in.q_eps);
    float q_reg[rows];
    load(q_reg, q);
    float attn = 0.0f;
#pragma unroll
    for (int r = 0; r < rows; r++) {
        attn += s_shard[r]*__fmul_rn(in.q_scale, __fmul_rn(q_rms, q_reg[r]));
    }
    attn = warp_reduce_sum<lanes>(attn);
    if (lane == 0) {
        dst[((int64_t) (steps - 1)*H + h_idx)*S_v + col] = attn*scale;
    }

    float4 * out = (float4 *) (state + col_offset) + lane*(rows/4);
#pragma unroll
    for (int r = 0; r < rows/4; r++) {
        out[r] = make_float4(s_shard[4*r + 0], s_shard[4*r + 1], s_shard[4*r + 2], s_shard[4*r + 3]);
    }
}

// GGML_CUDA_GDN_SEGMENTS=0: one column per warp for square states
static bool gdn_segments_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GDN_SEGMENTS");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

template <bool KDA, bool keep_rs_t, bool TREE_MODE, bool L2NORM>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d, const int * parent_ids_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K,
        const int32_t * state_ids, int64_t state_row_stride, float q_eps, float k_eps,
        const float * g_a, float g_scale, int beta_sigmoid, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, TREE_MODE, L2NORM>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, parent_ids_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                state_ids, state_row_stride, q_eps, k_eps, g_a, g_scale, beta_sigmoid);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, TREE_MODE, L2NORM>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, parent_ids_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                state_ids, state_row_stride, q_eps, k_eps, g_a, g_scale, beta_sigmoid);
            break;
        case 64:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, TREE_MODE, L2NORM>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, parent_ids_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                state_ids, state_row_stride, q_eps, k_eps, g_a, g_scale, beta_sigmoid);
            break;
        case 128:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, TREE_MODE, L2NORM>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, parent_ids_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                state_ids, state_row_stride, q_eps, k_eps, g_a, g_scale, beta_sigmoid);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];
    // Optional src[6] = parent_ids i32 [n_tokens * n_seqs] for TREE_MODE
    ggml_tensor * src_parent = dst->src[6];

    // folded l2_norm / state get_rows, see ggml_cuda_graph_fusion_plan
    const ggml_cuda_gdn_prologue * pro = src_parent == nullptr ? ggml_cuda_graph_fusion_gdn(ctx, dst) : nullptr;
    const bool l2norm = pro != nullptr && pro->q_src != nullptr && pro->k_src != nullptr;
    if (l2norm) {
        src_q = pro->q_src;
        src_k = pro->k_src;
    }
    const int32_t * state_ids        = pro != nullptr ? pro->state_ids : nullptr;
    const int64_t   state_row_stride = pro != nullptr ? pro->state_row_stride : 0;
    const float     q_eps            = l2norm ? pro->q_eps : 0.0f;
    const float     k_eps            = l2norm ? pro->k_eps : 0.0f;
    const float *   g_a              = pro != nullptr && pro->g_raw != nullptr ? pro->g_a : nullptr;
    const float     g_scale          = g_a != nullptr ? pro->g_scale : 0.0f;
    const int       beta_sigmoid     = pro != nullptr && pro->beta_raw != nullptr;

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_k      = neq0;
    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_k);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = g_a != nullptr ? pro->g_raw : (const float *) src_g->data;
    const float * b_d = beta_sigmoid ? pro->beta_raw : (const float *) src_beta->data;

    const float * s_d   = state_ids != nullptr ? pro->state_rows : (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    const int * parent_ids_d = nullptr;
    if (src_parent != nullptr) {
        GGML_ASSERT(src_parent->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_contiguous(src_parent));
        GGML_ASSERT(ggml_nelements(src_parent) == n_tokens * n_seqs);
        parent_ids_d = (const int *) src_parent->data;
    }
    const bool tree_mode = parent_ids_d != nullptr;

    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_k);

    cudaStream_t stream = ctx.stream();

    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = (!tree_mode) && (K > 1);

    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_k * S_v * H * n_seqs;
    if (cache != nullptr && !tree_mode) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    if (tree_mode) {
        // TREE_MODE: keep_rs_t=false (we write intermediates separately)
        if (kda) {
            launch_gated_delta_net<true, false, true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, parent_ids_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, nullptr, 0, 0.0f, 0.0f, nullptr, 0.0f, 0, stream);
        } else {
            launch_gated_delta_net<false, false, true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, parent_ids_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, nullptr, 0, 0.0f, 0.0f, nullptr, 0.0f, 0, stream);
        }
        return;
    }

    const int  out_stride  = std::max(1, ggml_get_op_params_i32(dst, 1));
    const bool interleaved = ggml_get_op_params_i32(dst, 2) != 0;

    // the plan checked shapes and layouts
    if (const ggml_cuda_gdn_step * step = ggml_cuda_graph_fusion_gdn_step(ctx, dst)) {
        const auto launch_step = [&](auto s_k_c) {
            const ggml_cuda_kernel_launch_params launch_params(dim3(H, 1, S_v/16), dim3(32, 4, 1), 0, stream);
            ggml_cuda_kernel_launch(gated_delta_net_step_cuda<decltype(s_k_c)::value>, launch_params, *step, s_d, state_ids, state_row_stride,
                dst_d, state_d, (int) S_v, (int) H, (int) n_tokens, (int) neqk1, init_fastdiv_values(interleaved ? H/neqk1 : neqk1), interleaved, scale);
        };
        if (S_k == 64) {
            launch_step(std::integral_constant<int, 64>{});
        } else {
            launch_step(std::integral_constant<int, 128>{});
        }
        return;
    }
    const auto aligned    = [](std::initializer_list<const float *> ptrs, std::initializer_list<int64_t> strides) {
        return std::all_of(ptrs.begin(), ptrs.end(), [](const float * p) { return (uintptr_t) p % sizeof(float4) == 0; }) &&
               std::all_of(strides.begin(), strides.end(), [](int64_t s) { return s % 4 == 0; });
    };
    const bool segments = (S_k == 64 || S_k == 128) && S_v % 16 == 0 && ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 32 &&
        aligned({ q_d, k_d, s_d, state_d, kda ? g_d : nullptr }, { sq1, sq2, sq3, state_row_stride, state_slot_stride }) &&
        (S_k != S_v || interleaved || gdn_segments_enabled());
    GGML_ASSERT(segments || (S_k == S_v && !interleaved));

    auto launch_seg = [&](auto s_k_c, auto kda_c, auto keep_rs_c, auto l2norm_c) {
        const dim3 grid_dims(H, n_seqs, S_v/16);
        const dim3 block_dims(32, 4, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
        ggml_cuda_kernel_launch(gated_delta_net_seg_cuda<decltype(s_k_c)::value, decltype(kda_c)::value, decltype(keep_rs_c)::value, decltype(l2norm_c)::value>,
            launch_params, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, S_v, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
            init_fastdiv_values(interleaved ? H/neqk1 : neqk1), interleaved, init_fastdiv_values(rq3), scale, state_slot_stride, K, out_stride, state_ids, state_row_stride,
            q_eps, k_eps, g_a, g_scale, beta_sigmoid);
    };

    auto launch = [&](auto kda_c, auto keep_rs_c, auto l2norm_c) {
        if (segments) {
            if (S_k == 64) {
                launch_seg(std::integral_constant<int, 64>{}, kda_c, keep_rs_c, l2norm_c);
            } else {
                launch_seg(std::integral_constant<int, 128>{}, kda_c, keep_rs_c, l2norm_c);
            }
            return;
        }
        launch_gated_delta_net<decltype(kda_c)::value, decltype(keep_rs_c)::value, false, decltype(l2norm_c)::value>(
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, nullptr,
            S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, q_eps, k_eps,
            g_a, g_scale, beta_sigmoid, stream);
    };
    auto launch_l2 = [&](auto kda_c, auto keep_rs_c) {
        if (l2norm) {
            launch(kda_c, keep_rs_c, std::true_type{});
        } else {
            launch(kda_c, keep_rs_c, std::false_type{});
        }
    };
    if (kda) {
        if (keep_rs) {
            launch_l2(std::true_type{}, std::true_type{});
        } else {
            launch_l2(std::true_type{}, std::false_type{});
        }
    } else {
        if (keep_rs) {
            launch_l2(std::false_type{}, std::true_type{});
        } else {
            launch_l2(std::false_type{}, std::false_type{});
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
