#include "top-k-mask.cuh"
#include "convert.cuh"

// One block per mask row. The row is filled with -inf first; then the member cells of the live picks and the
// extra cells copy the mask value. Several threads may write the same cell, always with the same value.
template <typename T>
static __global__ void k_top_k_mask(
        const char * __restrict__ mask, const char * __restrict__ top_k, const char * __restrict__ score,
        const char * __restrict__ blocks, const char * __restrict__ extra, char * __restrict__ dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t n_top, const int64_t n_blk, const int64_t n_pick, const int64_t n_extra,
        const int64_t m_ne1, const int64_t m_ne2, const int64_t m_ne3,
        const size_t m_nb1, const size_t m_nb2, const size_t m_nb3,
        const size_t d_nb1, const size_t d_nb2, const size_t d_nb3,
        const size_t t_nb0, const size_t t_nb1, const size_t t_nb2, const size_t t_nb3,
        const size_t s_nb0, const size_t s_nb1, const size_t s_nb2, const size_t s_nb3,
        const size_t b_nb0, const size_t b_nb1,
        const size_t e_nb0, const size_t e_nb1, const size_t e_nb2, const size_t e_nb3) {
    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T * mask_row = (const T *) (mask + (i1 % m_ne1)*m_nb1 + (i2 % m_ne2)*m_nb2 + (i3 % m_ne3)*m_nb3);
    T * dst_row = (T *) (dst + i1*d_nb1 + i2*d_nb2 + i3*d_nb3);

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    for (int64_t c = threadIdx.x; c < n_kv; c += blockDim.x) {
        dst_row[c] = ninf;
    }
    __syncthreads();

    const char * top_k_row = top_k + i1*t_nb1 + i2*t_nb2 + i3*t_nb3;

    for (int64_t j = threadIdx.x; j < n_top*n_blk; j += blockDim.x) {
        const int64_t jt = j / n_blk;
        const int64_t k  = j % n_blk;

        const int32_t p = *(const int32_t *) (top_k_row + jt*t_nb0);
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score) {
            const float s = *(const float *) (score + p*s_nb0 + i1*s_nb1 + i2*s_nb2 + i3*s_nb3);
            if (!(s > -INFINITY)) {
                continue;
            }
        }
        const int32_t c = blocks ? *(const int32_t *) (blocks + k*b_nb0 + p*b_nb1) : p;
        if (c >= 0 && c < n_kv) {
            dst_row[c] = mask_row[c];
        }
    }

    if (extra) {
        const char * extra_row = extra + i1*e_nb1 + i2*e_nb2 + i3*e_nb3;
        for (int64_t j = threadIdx.x; j < n_extra; j += blockDim.x) {
            const int32_t c = *(const int32_t *) (extra_row + j*e_nb0);
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int64_t n_kv    = mask->ne[0];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    if (n_rows == 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const dim3 grid((unsigned) n_rows);
    const dim3 block(256);

#define TOP_K_MASK_ARGS \
        (const char *) mask->data, (const char *) top_k->data, \
        score  ? (const char *) score->data  : nullptr, \
        blocks ? (const char *) blocks->data : nullptr, \
        extra  ? (const char *) extra->data  : nullptr, \
        (char *) dst->data, \
        n_kv, dst->ne[1], dst->ne[2], n_top, n_blk, n_pick, n_extra, \
        mask->ne[1], mask->ne[2], mask->ne[3], mask->nb[1], mask->nb[2], mask->nb[3], \
        dst->nb[1], dst->nb[2], dst->nb[3], \
        top_k->nb[0], top_k->nb[1], top_k->nb[2], top_k->nb[3], \
        score  ? score->nb[0]  : 0, score  ? score->nb[1] : 0, score ? score->nb[2] : 0, score ? score->nb[3] : 0, \
        blocks ? blocks->nb[0] : 0, blocks ? blocks->nb[1] : 0, \
        extra  ? extra->nb[0]  : 0, extra  ? extra->nb[1] : 0, extra ? extra->nb[2] : 0, extra ? extra->nb[3] : 0

    if (dst->type == GGML_TYPE_F16) {
        k_top_k_mask<half><<<grid, block, 0, stream>>>(TOP_K_MASK_ARGS);
    } else {
        k_top_k_mask<float><<<grid, block, 0, stream>>>(TOP_K_MASK_ARGS);
    }
#undef TOP_K_MASK_ARGS
}
