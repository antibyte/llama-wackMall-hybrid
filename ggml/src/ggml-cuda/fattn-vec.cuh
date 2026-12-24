// The experimental Turbo4 V specialization is adapted from the MIT-licensed
// TheTom/llama-cpp-turboquant implementation at commit 284ffc73181f.
// It has been modified for GGML_TYPE_TURBO4_K and wackMall's 68-byte block.

#include "common.cuh"
#include "fattn-common.cuh"

static int ggml_cuda_fattn_vec_get_nthreads_host(const int cc) {
    return 128;
    GGML_UNUSED(cc);
}

static constexpr __device__ int ggml_cuda_fattn_vec_get_nthreads_device() {
    return 128;
}

// Currently llvm with the amdgcn target does not support unrolling loops
// that contain a break that can not be resolved at compile time.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif // __clang__
// mask_f32: the mask is F32 (only for one query with F16 K/V, see ggml_cuda_flash_attn_ext_vec_case)
// ngqa > 1 (GGML_CUDA_FA_VEC_GQA, GGML_CUDA_FA_VEC_GQA_QUANT): the ncols columns of a block are ncols/ngqa queries x
// ngqa consecutive Q heads that share one K/V head (column j: query j/ngqa, head j%ngqa), so the block reads K and V
// once for all of them instead of once per column. ngqa divides the GQA ratio; a larger group is split over blocks.
template<int D, int ncols, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool mask_f32 = false, int ngqa = 1> // D == head size
__launch_bounds__(ggml_cuda_fattn_vec_get_nthreads_device(), 1)
static __global__ void flash_attn_ext_vec(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const fattn_indexed_bias bias) {
    GGML_UNUSED(bias); // only the tile kernel takes an indexed bias
    ggml_cuda_pdl_lc();
#ifdef FLASH_ATTN_AVAILABLE
    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    const int  * GGML_CUDA_RESTRICT KV_max   = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(D == 128 || D == 256)) {
        GGML_UNUSED_VARS(Q, K, V, mask, sinks, KV_max, dst, dst_meta, scale,
            max_bias, m0, m1, n_head_log2, logit_softcap,
            ne00, ne01, ne02, ne03,
                  nb01, nb02, nb03,
            ne10, ne11, ne12, ne13,
                  nb11, nb12, nb13,
                  nb21, nb22, nb23,
                  ne31, ne32, ne33,
                  nb31, nb32, nb33);
        NO_DEVICE_CODE;
        return;
    }

    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

#ifdef GGML_USE_HIP
#ifdef RDNA
    constexpr int nthreads_KQ_q = 2;
#else
    constexpr int nthreads_KQ_q = 4;
#endif // RDNA
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#else
    // with ngqa > 1 the block computes ngqa dot products per K row: 4 threads per row let one warp reduction serve
    // 8 rows, 8 threads per row if the Q registers (ncols*D/16 ints per thread) would spill
    constexpr int nthreads_KQ_q = ngqa > 1 ? (ncols*D <= 6*256 ? 4 : 8) : (D/4 < 32 ? D/4 : 32);
    constexpr int nthreads_V_q  = (D/4 < 32 ? D/4 : 32);
#endif // GGML_USE_HIP

    constexpr int nthreads     = ggml_cuda_fattn_vec_get_nthreads_device();
    constexpr bool V_is_turbo4 = type_V == GGML_TYPE_TURBO4_K;
    constexpr bool K_uses_float_query = type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_BF16
#ifndef GGML_CUDA_TURBO4_KQ_DP4A
        || type_K == GGML_TYPE_TURBO4_K
#endif
        ;
    constexpr int nthreads_KQ = K_uses_float_query ? 128 / cpy_nb : nthreads_KQ_q;
    // Turbo4 V dequantization is scalar nibble decoding. Fewer cooperating
    // threads give each lane adjacent values and allow reuse of one scaled
    // centroid table across the full 128-value block.
    constexpr int nthreads_V  = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16) ? 128 / cpy_nb :
                                V_is_turbo4 ? (nthreads_V_q / 8 < 1 ? 1 : nthreads_V_q / 8) :
                                nthreads_V_q;

    static_assert(WARP_SIZE % nthreads_KQ == 0, "bad nthreads_K");
    static_assert(WARP_SIZE % nthreads_V  == 0, "bad nthreads_V");

    constexpr int V_rows_per_thread = (type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_BF16 || V_is_turbo4) ?
                                      2*cpy_ne : 4;
    constexpr int V_cols_per_iter   = WARP_SIZE / nthreads_V;

    // q8_0 K with fewer than QI8_0 threads per row: the threads take consecutive ints of a block (see vec_dot_fattn_vec_KQ_q8_0_blocked)
    constexpr bool K_q8_0_blocked = type_K == GGML_TYPE_Q8_0 && ngqa > 1 && nthreads_KQ < QI8_0;
    constexpr vec_dot_KQ_t vec_dot_KQ = get_vec_dot_KQ<type_K, D, nthreads_KQ, K_q8_0_blocked>();
    constexpr bool Q_q8_1 = !K_uses_float_query;
#ifdef V_DOT2_F32_F16_AVAILABLE
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half,  V_rows_per_thread>();
#else
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, float, V_rows_per_thread>();
#endif // V_DOT2_F32_F16_AVAILABLE

    static_assert(ncols % ngqa == 0, "a GQA block holds whole groups of Q heads of one K/V head");
    constexpr int nq = ncols/ngqa; // queries per block
    const int ic0 = blockIdx.x * nq; // Index of the first Q/QKV column to work on.

    const int nz = ne02/ngqa;
    const int sequence = blockIdx.z / nz;
    const int head = (blockIdx.z - sequence*nz) * ngqa; // the first Q head of the block
    // column j: query ic0 + j/ngqa, Q head head + j%ngqa
    auto q_col_off = [&](const int j) { return (j/ngqa)*nb01 + (j%ngqa)*nb02; };
    auto col_ok = [&](const int j) { return nq == 1 || ic0 + j/ngqa < int(ne01.z); };
    auto dst_row = [&](const int j) { return (sequence*int(ne01.z) + ic0 + j/ngqa)*ne02 + head + j%ngqa; };
    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.
    Q += nb03*sequence + nb02* head              + nb01*ic0;
    K += nb13*sequence + nb12*(head / gqa_ratio);
    V += nb23*sequence + nb22*(head / gqa_ratio);

    // a mask with ne32 > 1 holds one slice per head (per-head bias, e.g. relative positions)
    using mask_t = typename std::conditional<mask_f32, float, half>::type;
    const mask_t * maskh = (const mask_t *) (mask + nb33*(sequence % ne33) + nb32*(head % ne32) + nb31*ic0);
    // mask of column j: the row of its query, in the slice of its head if the mask has one per head
    const int mask_row_ne  = nb31/int(sizeof(mask_t));
    const int mask_head_ne = ngqa > 1 && ne32 > 1 ? nb32/int(sizeof(mask_t)) : 0;
    auto mask_col_off = [&](const int j) { return (j/ngqa)*mask_row_ne + (j%ngqa)*mask_head_ne; };

    const float slope = get_alibi_slope(max_bias, head, n_head_log2, m0, m1);

    static_assert(D % (2*WARP_SIZE) == 0, "D not divisible by 2*WARP_SIZE == 64.");
    constexpr int nwarps = nthreads / WARP_SIZE;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    __builtin_assume(tid < nthreads);

    constexpr int ne_KQ      = ncols*(D > nthreads ? D : nthreads); // KQ holds nthreads values per column
    constexpr int ne_combine = nwarps*V_cols_per_iter*D;
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2            VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ half   KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#else
    float2           VKQ[ncols][(D/2)/nthreads_V] = {{{0.0f, 0.0f}}};
    __shared__ float  KQ[ne_KQ > ne_combine ? ne_KQ : ne_combine];
#endif // V_DOT2_F32_F16_AVAILABLE

    float KQ_max[ncols];
    float KQ_sum[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        KQ_max[j] = -FLT_MAX/2.0f;
        KQ_sum[j] = 0.0f;
    }

    // Convert Q to float2 (f16 K) or q8_1 (quantized K) and store in registers:
#ifdef V_DOT2_F32_F16_AVAILABLE
    half2  Q_reg[ncols][(D/2)/nthreads_KQ]; // Will be initialized completely.
#else
    __align__(16) float2 Q_reg[ncols][(D/2)/nthreads_KQ] = {{{0.0f, 0.0f}}}; // May be only partially initialized.
#endif // V_DOT2_F32_F16_AVAILABLE
    int    Q_i32[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];
    float2  Q_ds[ncols][1 > D/(sizeof(int)*nthreads_KQ) ? 1 : D/(sizeof(int)*nthreads_KQ)];

    ggml_cuda_pdl_sync();
    if constexpr (Q_q8_1) {
#pragma unroll
        for (int j0 = 0; j0 < ncols; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j0 + nwarps > ncols && j >= ncols) {
                break;
            }

            // Reuse KQ as temporary storage for converting Q to q8_1:
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

            // Set memory to zero if out of bounds:
            if (ncols > 1 && !col_ok(j)) {
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += WARP_SIZE) {
                    const int i = i0 + threadIdx.x;

                    if (i0 + WARP_SIZE <= int(D/sizeof(int)) || i < int(D/sizeof(int))) {
                        tmp_q_i32[i] = 0;
                    }
                }
                if (threadIdx.x < D/QK8_1) {
                    tmp_q_ds[threadIdx.x] = make_float2(0.0f, 0.0f);
                }
            } else {
                const float * Q_f = (const float *) (Q + q_col_off(j));
                constexpr int nthreads_quantize = D/sizeof(int) < WARP_SIZE ? D/sizeof(int) : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_quantize) {
                    quantize_q8_1_to_shared<float2, nthreads_quantize>
                        (Q_f + i0*sizeof(int), scale, tmp_q_i32 + i0, tmp_q_ds + i0/QI8_1);
                }
            }
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            int    * tmp_q_i32 = (int    *) &KQ[j*D];
            float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + D/sizeof(int));

#pragma unroll
            for (int i0 = 0; i0 < int(D/sizeof(int)); i0 += nthreads_KQ) {
                const int r = i0/nthreads_KQ;
                const int i = K_q8_0_blocked ?
                    (r/(QI8_0/nthreads_KQ))*QI8_0 + (threadIdx.x % nthreads_KQ)*(QI8_0/nthreads_KQ) + r%(QI8_0/nthreads_KQ) :
                    i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ);

                Q_i32[j][r] = tmp_q_i32[i];
                Q_ds[j][r]  = tmp_q_ds[i/QI8_1];
            }
        }

        __syncthreads();
    } else {
#ifdef V_DOT2_F32_F16_AVAILABLE
        const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + q_col_off(j));
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;

                __align__(16) float2 tmp[cpy_ne] = {{0.0f, 0.0f}};
                if (ncols == 1 || col_ok(j)) {
                    ggml_cuda_memcpy_1<cpy_nb>(tmp,            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(tmp + cpy_ne/2, &Q_j[i + cpy_ne/2]);
                }
#pragma unroll
                for (int i1 = 0; i1 < cpy_ne; ++i1) {
                    Q_reg[j][i0/nthreads_KQ + i1] = make_half2(tmp[i1].x, tmp[i1].y);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k] *= scale_h2;
            }
        }
#else
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const float2 * Q_j = (const float2 *) (Q + q_col_off(j));
#pragma unroll
            for (int i0 = 0; i0 < D/2; i0 += nthreads_KQ*cpy_ne) {
                const int i = i0 + (nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ)*cpy_ne;
                if (ncols == 1 || col_ok(j)) {
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ],            &Q_j[i]);
                    ggml_cuda_memcpy_1<cpy_nb>(&Q_reg[j][i0/nthreads_KQ + cpy_ne/2], &Q_j[i + cpy_ne/2]);
                }
            }
#pragma unroll
            for (int k = 0; k < (D/2)/nthreads_KQ; ++k) {
                Q_reg[j][k].x *= scale;
                Q_reg[j][k].y *= scale;
            }
        }
#endif // V_DOT2_F32_F16_AVAILABLE
    }

    const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    K     += blockIdx.y*nthreads * nb11;
    V     += blockIdx.y*nthreads * nb21;
    maskh += blockIdx.y*nthreads;
    for (int k_VKQ_0 = blockIdx.y*nthreads; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nthreads,
             // Increment pointers after each loop:
             K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21, maskh += gridDim.y*nthreads) {

        // F32 masks (relative-position bias with a sliding window): skip tiles the mask hides completely,
        // they add exp(-inf) = 0 and leave the running maximum unchanged
        if constexpr (mask_f32 && (ncols == 1 || ngqa > 1)) {
            bool live = false;
            if (mask) {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    live = live || maskh[mask_col_off(j) + tid] != -INFINITY;
                }
            }
            if (mask && !__syncthreads_or(live)) {
                continue;
            }
        }

        // Calculate KQ tile and keep track of new maximum KQ values:
        float KQ_reg[ncols]; // KQ in registers.

        float KQ_max_new[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            KQ_max_new[j] = KQ_max[j];
        }

#pragma unroll
        for (int i_KQ_0 = 0; i_KQ_0 < nthreads_KQ; ++i_KQ_0) {
            const int i_KQ = threadIdx.y*WARP_SIZE + (nthreads_KQ == WARP_SIZE ? 0 : (threadIdx.x & ~(nthreads_KQ-1))) + i_KQ_0;

#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float sum = vec_dot_KQ(K + i_KQ*nb11, Q_reg[j], Q_i32[j], Q_ds[j]);
                sum = warp_reduce_sum<nthreads_KQ>(sum);

                if (use_logit_softcap) {
                    sum = logit_softcap*tanhf(sum);
                }

                if (mask && (ncols == 1 || col_ok(j))) {
                    sum += slope*float(maskh[mask_col_off(j) + i_KQ]);
                }

                KQ_max_new[j] = fmaxf(KQ_max_new[j], sum + FATTN_KQ_MAX_OFFSET);

                if ((nthreads_KQ == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_KQ) == uint32_t(i_KQ_0)) {
                    KQ_reg[j] = sum;
                }
            }
        }

#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int offset = nthreads_KQ; offset < WARP_SIZE; offset <<= 1) {
                KQ_max_new[j] = fmaxf(KQ_max_new[j], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[j], offset, WARP_SIZE));
            }
            const float KQ_max_scale = expf(KQ_max[j] - KQ_max_new[j]);
            KQ_max[j] = KQ_max_new[j];

            KQ_reg[j] = expf(KQ_reg[j] - KQ_max[j]);
            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + KQ_reg[j];
            KQ[j*nthreads + tid] = KQ_reg[j];

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }

#ifndef GGML_USE_HIP
        __syncwarp();
#endif // GGML_USE_HIP

#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += V_cols_per_iter) {
            const int k = threadIdx.y*WARP_SIZE + k0 + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V);

#ifdef V_DOT2_F32_F16_AVAILABLE
            half2 KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = __half2half2(KQ[j*nthreads + k]);
            }
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                half2 tmp[V_rows_per_thread/2];
                if constexpr (type_V == GGML_TYPE_BF16) {
                    float2 tmp_f[V_rows_per_thread/2];
                    dequantize_V(V + k*nb21, tmp_f,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
                        tmp[i_VKQ_1] = __float22half2_rn(tmp_f[i_VKQ_1]);
                    }
                } else {
                    dequantize_V(V + k*nb21, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
                }
#pragma unroll
                for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1] += tmp[i_VKQ_1]*KQ_k[j];
                    }
                }
            }
#else
            float KQ_k[ncols];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                KQ_k[j] = KQ[j*nthreads + k];
            }
            if constexpr (V_is_turbo4) {
                const block_turbo4_k * vb = (const block_turbo4_k *) (V + k*nb21);
                int prev_ib = -1;
                float scaled_centroids[16];

#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    const int i0 = 2*i_VKQ_0 + (threadIdx.x % nthreads_V)*V_rows_per_thread;
                    const int ib = i0 / QK_TURBO4_K;
                    const int j0 = i0 % QK_TURBO4_K;

                    if (ib != prev_ib) {
                        prev_ib = ib;
                        const float norm = __half2float(vb[ib].norm);
#pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            scaled_centroids[c] = norm*turbo4_k_centroids_cuda[c];
                        }
                    }

                    const uint8_t packed0 = vb[ib].qs[j0/2 + 0];
                    const uint8_t packed1 = vb[ib].qs[j0/2 + 1];
                    const uint8_t idx0 =  packed0       & 0x0f;
                    const uint8_t idx1 = (packed0 >> 4) & 0x0f;
                    const uint8_t idx2 =  packed1       & 0x0f;
                    const uint8_t idx3 = (packed1 >> 4) & 0x0f;

                    for (int j = 0; j < ncols; ++j) {
                        VKQ[j][i_VKQ_0/nthreads_V + 0].x += scaled_centroids[idx0]*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + 0].y += scaled_centroids[idx1]*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + 1].x += scaled_centroids[idx2]*KQ_k[j];
                        VKQ[j][i_VKQ_0/nthreads_V + 1].y += scaled_centroids[idx3]*KQ_k[j];
                    }
                }
            } else {
#pragma unroll
                for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
                    float2 tmp[V_rows_per_thread/2];
                    dequantize_V(V + k*nb21, tmp,
                        2*i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*V_rows_per_thread);
#pragma unroll
                    for (int i_VKQ_1 = 0; i_VKQ_1 < V_rows_per_thread/2; ++i_VKQ_1) {
#pragma unroll
                        for (int j = 0; j < ncols; ++j) {
                            VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].x += tmp[i_VKQ_1].x*KQ_k[j];
                            VKQ[j][i_VKQ_0/nthreads_V + i_VKQ_1].y += tmp[i_VKQ_1].y*KQ_k[j];
                        }
                    }
                }
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    if (sinks && blockIdx.y == 0) {
        // warp j % nwarps adds the sink of column j; j stays a compile-time index, so KQ_max, KQ_sum and VKQ
        // remain registers (a runtime index puts the arrays in local memory)
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            if (j % nwarps != int(threadIdx.y)) {
                continue;
            }
            const float sink = ((const float *) sinks)[head + j%ngqa];

            const float kqmax_new_j = fmaxf(sink, KQ_max[j]);
            const float KQ_max_scale = expf(KQ_max[j] - kqmax_new_j);
            KQ_max[j] = kqmax_new_j;

            KQ_sum[j] = KQ_sum[j]*KQ_max_scale + (threadIdx.x == 0 ? expf(sink - KQ_max[j]) : 0.0f);

#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale, KQ_max_scale);
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V] *= KQ_max_scale_h2;
            }
#else
#pragma unroll
            for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
                VKQ[j][i_VKQ_0/nthreads_V].x *= KQ_max_scale;
                VKQ[j][i_VKQ_0/nthreads_V].y *= KQ_max_scale;
            }
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    __shared__ float KQ_max_shared[ncols][WARP_SIZE];
    __shared__ float KQ_sum_shared[ncols][WARP_SIZE];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.y == 0) {
            KQ_max_shared[j][threadIdx.x] = -FLT_MAX/2.0f;
            KQ_sum_shared[j][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        if (threadIdx.x == 0) {
            KQ_max_shared[j][threadIdx.y] = KQ_max[j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int j_VKQ = 0; j_VKQ < ncols; ++j_VKQ) {
        if (ncols > 1 && !col_ok(j_VKQ)) {
            break;
        }

        float kqmax_new = KQ_max_shared[j_VKQ][threadIdx.x];
        kqmax_new = warp_reduce_max(kqmax_new);
        const float kqmax_scale = expf(KQ_max[j_VKQ] - kqmax_new);
        KQ_max[j_VKQ] = kqmax_new;

#ifdef V_DOT2_F32_F16_AVAILABLE
        half2 * VKQ_tmp = (half2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

        const half2 kqmax_scale_h2 = make_half2(kqmax_scale, kqmax_scale);
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V] *= kqmax_scale_h2;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread*sizeof(half)>(VKQ_tmp + i_VKQ, &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
        }
#else
        float2 * VKQ_tmp = (float2 *) KQ + threadIdx.y*(V_cols_per_iter*D/2)
            + (nthreads_V == WARP_SIZE ? 0 : threadIdx.x / nthreads_V)*(D/2);

#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V) {
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].x *= kqmax_scale;
            VKQ[j_VKQ][i_VKQ_0/nthreads_V].y *= kqmax_scale;
        }
#pragma unroll
        for (int i_VKQ_0 = 0; i_VKQ_0 < D/2; i_VKQ_0 += nthreads_V*V_rows_per_thread/2) {
            const int i_VKQ = i_VKQ_0 + (nthreads_V == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads_V)*(V_rows_per_thread/2);

            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ,                       &VKQ[j_VKQ][i_VKQ_0/nthreads_V]);
            ggml_cuda_memcpy_1<V_rows_per_thread/2*sizeof(float)>(VKQ_tmp + i_VKQ + V_rows_per_thread/4, &VKQ[j_VKQ][i_VKQ_0/nthreads_V + V_rows_per_thread/4]);
        }
#endif // V_DOT2_F32_F16_AVAILABLE

        KQ_sum[j_VKQ] *= kqmax_scale;
        KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);
        if (threadIdx.x == 0) {
            KQ_sum_shared[j_VKQ][threadIdx.y] = KQ_sum[j_VKQ];
        }

        __syncthreads();

        if (nthreads <= D || tid < D) {
            KQ_sum[j_VKQ] = KQ_sum_shared[j_VKQ][threadIdx.x];
            KQ_sum[j_VKQ] = warp_reduce_sum(KQ_sum[j_VKQ]);

#pragma unroll
            for (int i0 = 0; i0 < D; i0 += nthreads) {
                float dst_val = 0;
#pragma unroll
                for (int w = 0; w < nwarps; ++w) {
#pragma unroll
                    for (int v = 0; v < V_cols_per_iter; ++v) {
                        dst_val += float(KQ[w*V_cols_per_iter*D + v*D + i0 + tid]);
                    }
                }
                if (gridDim.y == 1) {
                    dst_val /= KQ_sum[j_VKQ];
                }
                dst[(dst_row(j_VKQ)*gridDim.y + blockIdx.y)*D + i0 + tid] = dst_val;
            }
        }

        if (j_VKQ < ncols-1) {
            __syncthreads();
        }

    }

    if (gridDim.y != 1) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            if (tid == j && (ncols == 1 || col_ok(j))) {
                dst_meta[dst_row(j)*gridDim.y + blockIdx.y] = make_float2(KQ_max[j], KQ_sum[j]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif // __clang__

template <int D, int cols_per_block, ggml_type type_K, ggml_type type_V, bool use_logit_softcap, bool mask_f32 = false, int ngqa = 1>
void ggml_cuda_flash_attn_ext_vec_case_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps   = nthreads / WARP_SIZE;
    fattn_kernel_t fattn_kernel = flash_attn_ext_vec<D, cols_per_block, type_K, type_V, use_logit_softcap, mask_f32, ngqa>;
    const bool need_f16_K = type_K == GGML_TYPE_F16;
    const bool need_f16_V = type_V == GGML_TYPE_F16;
    constexpr size_t nbytes_shared = 0;
    // the kernel walks nthreads KV rows per iteration: packed blocks (fewer per K/V head) may split the KV that finely
    const int nbatch_fa = ngqa > 1 ? nthreads : D;
    launch_fattn<D, cols_per_block/ngqa, ngqa>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, nbatch_fa, need_f16_K, need_f16_V, false);
}

// GGML_CUDA_FA_VEC_GQA_QUANT=N (default 0 = off): decode (and small batches, see _MAXQ) with q8_0 K/V and an F16 mask
// puts up to N columns, Q heads that share a K/V head x queries, in one block, so the block reads K and V once for all
// of them instead of once per column. Off by default: only measured on Turing without tensor cores (GTX 1660 Ti).
static int ggml_cuda_fattn_vec_gqa_quant_max() {
    static const int value = []() {
        const char * env = getenv("GGML_CUDA_FA_VEC_GQA_QUANT");
        return env == nullptr ? 0 : std::max(0, atoi(env));
    }();
    return value;
}

// GGML_CUDA_FA_VEC_GQA_QUANT_FILL=P (default 100, 0 = always pack): pack only if the packed blocks, one per group of
// Q heads and 128 KV cells, cover P % of the SMs; with fewer blocks (short KV, few K/V heads) packing was slower
static int ggml_cuda_fattn_vec_gqa_quant_fill() {
    static const int value = []() {
        const char * env = getenv("GGML_CUDA_FA_VEC_GQA_QUANT_FILL");
        return env == nullptr ? 100 : std::max(0, atoi(env));
    }();
    return value;
}

// GGML_CUDA_FA_VEC_GQA_QUANT_MAXQ=M (default 8, 1 = one query only): batches of up to M queries (speculative verify)
// take the packed path too, a block then holds up to 4 queries x a group of Q heads
static int ggml_cuda_fattn_vec_gqa_quant_maxq() {
    static const int value = []() {
        const char * env = getenv("GGML_CUDA_FA_VEC_GQA_QUANT_MAXQ");
        return env == nullptr ? 8 : std::max(1, atoi(env));
    }();
    return value;
}

// GGML_CUDA_FA_VEC_GQA=1 (default 0): decode with F16 K/V, one block per K/V head computes its 2-4 Q heads, so K and V are
// read once per group instead of once per Q head. For F32 masks (Inkling: 24 Q heads on 8 K/V heads), and for F16 masks if
// the tile kernel cannot pack the group (it takes powers of two; Dory 2: 24 on 8).
static bool ggml_cuda_fattn_vec_gqa_f16() {
    static const bool value = getenv("GGML_CUDA_FA_VEC_GQA") != nullptr && atoi(getenv("GGML_CUDA_FA_VEC_GQA")) != 0;
    return value;
}

// F16 mask: true if ggml_cuda_flash_attn_ext_vec_case packs the 3 Q heads of a K/V head
static bool ggml_cuda_fattn_vec_gqa_f16_mask(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    return ggml_cuda_fattn_vec_gqa_f16() && Q->ne[1] == 1 && Q->ne[2] == 3*K->ne[2] && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
        (Q->ne[0] == 64 || Q->ne[0] == 128 || Q->ne[0] == 256) && V->ne[0] == Q->ne[0] && max_bias == 0.0f && logit_softcap == 0.0f &&
        (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1));
}

struct ggml_cuda_fattn_vec_gqa_layout {
    int heads;   // Q heads per block, 0 = no packing
    int queries; // queries per block
};

// block layout for GGML_CUDA_FA_VEC_GQA_QUANT among the instantiated ones: the fewest blocks per K/V head (each block
// reads K/V once), then the fewest padded columns, then the most heads per block
static ggml_cuda_fattn_vec_gqa_layout ggml_cuda_fattn_vec_gqa_quant_layout(const ggml_tensor * dst, const int nsm) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int     max_ncols = ggml_cuda_fattn_vec_gqa_quant_max();
    const int64_t nq        = Q->ne[1];
    if (max_ncols < 2 || nq > ggml_cuda_fattn_vec_gqa_quant_maxq() || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 ||
            (Q->ne[0] != 64 && Q->ne[0] != 128 && Q->ne[0] != 256) || V->ne[0] != Q->ne[0] || max_bias != 0.0f ||
            logit_softcap != 0.0f || (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1)) ||
            Q->ne[2] % K->ne[2] != 0) {
        return {0, 0};
    }
    const int gqa = int(Q->ne[2] / K->ne[2]);

    static constexpr int layouts[][2] = {{8, 1}, {6, 1}, {4, 1}, {3, 1}, {2, 1}, {4, 2}, {3, 2}, {2, 2}, {2, 3}, {2, 4}};
    ggml_cuda_fattn_vec_gqa_layout best = {0, 0};
    int64_t best_blocks = 0;
    int64_t best_cols   = 0;
    for (const auto & l : layouts) {
        const int h = l[0];
        const int q = l[1];
        if (h*q > max_ncols || gqa % h != 0 || q > nq) {
            continue;
        }
        const int64_t blocks = (gqa/h)*((nq + q - 1)/q);
        const int64_t cols   = blocks*h*q;
        if (best.heads == 0 || blocks < best_blocks || (blocks == best_blocks && (cols < best_cols || (cols == best_cols && h > best.heads)))) {
            best        = {h, q};
            best_blocks = blocks;
            best_cols   = cols;
        }
    }
    if (best.heads == 0) {
        return best;
    }
    const int64_t nblocks = best_blocks*K->ne[2]*Q->ne[3]*((K->ne[1] + 127)/128);
    return 100*nblocks >= int64_t(ggml_cuda_fattn_vec_gqa_quant_fill())*nsm ? best : ggml_cuda_fattn_vec_gqa_layout{0, 0};
}

template <int D, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_vec_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q   = dst->src[0];

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if constexpr (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0) {
        const ggml_cuda_fattn_vec_gqa_layout l = ggml_cuda_fattn_vec_gqa_quant_layout(dst, ggml_cuda_info().devices[ctx.device].nsm);
        // template: D, columns = heads x queries, K, V, softcap, F32 mask, heads
        switch (16*l.heads + l.queries) {
            case 16*8 + 1: ggml_cuda_flash_attn_ext_vec_case_impl<D, 8, type_K, type_V, false, false, 8>(ctx, dst); return;
            case 16*6 + 1: ggml_cuda_flash_attn_ext_vec_case_impl<D, 6, type_K, type_V, false, false, 6>(ctx, dst); return;
            case 16*4 + 1: ggml_cuda_flash_attn_ext_vec_case_impl<D, 4, type_K, type_V, false, false, 4>(ctx, dst); return;
            case 16*3 + 1: ggml_cuda_flash_attn_ext_vec_case_impl<D, 3, type_K, type_V, false, false, 3>(ctx, dst); return;
            case 16*2 + 1: ggml_cuda_flash_attn_ext_vec_case_impl<D, 2, type_K, type_V, false, false, 2>(ctx, dst); return;
            case 16*4 + 2: ggml_cuda_flash_attn_ext_vec_case_impl<D, 8, type_K, type_V, false, false, 4>(ctx, dst); return;
            case 16*3 + 2: ggml_cuda_flash_attn_ext_vec_case_impl<D, 6, type_K, type_V, false, false, 3>(ctx, dst); return;
            case 16*2 + 2: ggml_cuda_flash_attn_ext_vec_case_impl<D, 4, type_K, type_V, false, false, 2>(ctx, dst); return;
            case 16*2 + 3: ggml_cuda_flash_attn_ext_vec_case_impl<D, 6, type_K, type_V, false, false, 2>(ctx, dst); return;
            case 16*2 + 4: ggml_cuda_flash_attn_ext_vec_case_impl<D, 8, type_K, type_V, false, false, 2>(ctx, dst); return;
            default: break;
        }
    }

    const ggml_tensor * mask = dst->src[3];
    if (mask && mask->type == GGML_TYPE_F32) {
        // instantiated for F16 K/V only, one query, no softcap (ggml_cuda_get_best_fattn_kernel checks this)
        if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
            GGML_ASSERT(Q->ne[1] == 1 && logit_softcap == 0.0f);
            const bool gqa_pack = ggml_cuda_fattn_vec_gqa_f16();
            float max_bias;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const int gqa = int(Q->ne[2] / dst->src[1]->ne[2]);
            if (gqa_pack && max_bias == 0.0f && Q->ne[2] % dst->src[1]->ne[2] == 0) {
                switch (gqa) {
                    case 2: ggml_cuda_flash_attn_ext_vec_case_impl<D, 2, type_K, type_V, false, true, 2>(ctx, dst); return;
                    case 3: ggml_cuda_flash_attn_ext_vec_case_impl<D, 3, type_K, type_V, false, true, 3>(ctx, dst); return;
                    case 4: ggml_cuda_flash_attn_ext_vec_case_impl<D, 4, type_K, type_V, false, true, 4>(ctx, dst); return;
                    default: break;
                }
            }
            ggml_cuda_flash_attn_ext_vec_case_impl<D, 1, type_K, type_V, false, true>(ctx, dst);
        } else {
            GGML_ABORT("fatal error");
        }
        return;
    }

    if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
        if (ggml_cuda_fattn_vec_gqa_f16_mask(dst)) {
            ggml_cuda_flash_attn_ext_vec_case_impl<D, 3, type_K, type_V, false, false, 3>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] == 1) {
        constexpr int cols_per_block = 1;
        if (logit_softcap == 0.0f) {
            constexpr bool use_logit_softcap = false;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
        } else {
            constexpr bool use_logit_softcap = true;
            ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
        }
        return;
    }

    constexpr int cols_per_block = 2;
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
    } else {
        constexpr bool use_logit_softcap = true;
        ggml_cuda_flash_attn_ext_vec_case_impl<D, cols_per_block, type_K, type_V, use_logit_softcap>(ctx, dst);
    }
}

#define DECL_FATTN_VEC_CASE(D, type_K, type_V)                              \
    template void ggml_cuda_flash_attn_ext_vec_case                         \
    <D, type_K, type_V>(ggml_backend_cuda_context & ctx, ggml_tensor * dst) \

#define EXTERN_DECL_FATTN_VEC_CASES(D, type_K)             \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_F16);  \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q4_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q5_1); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_Q8_0); \
    extern DECL_FATTN_VEC_CASE(D, type_K, GGML_TYPE_BF16); \

EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES( 64, GGML_TYPE_BF16)

EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(128, GGML_TYPE_BF16)

EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_F16)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q4_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q5_1)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_Q8_0)
EXTERN_DECL_FATTN_VEC_CASES(256, GGML_TYPE_BF16)

extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_K, GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_K, GGML_TYPE_Q8_0);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_TURBO4_K, GGML_TYPE_TURBO4_K);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_K, GGML_TYPE_TURBO4_K);
extern DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q8_0, GGML_TYPE_TURBO4_K);
extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q8_0, GGML_TYPE_TURBO4_K);
