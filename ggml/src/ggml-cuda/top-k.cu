#include "argsort.cuh"
#include "top-k.cuh"

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2)
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 2
#endif      // GGML_CUDA_USE_CUB

// Ordered warp top-k for small power-of-two rows. Older CUB versions do not
// provide DeviceTopK and otherwise fall back to sorting every element.
template <int ncols>
static __global__ void top_k_f32_i32_cuda(const float * src, int * dst, const int nrows, const int k) {
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= nrows) {
        return;
    }

    constexpr int values_per_thread = ncols > WARP_SIZE ? ncols / WARP_SIZE : 1;
    float values[values_per_thread];
    bool  active[values_per_thread];

#pragma unroll
    for (int i = 0; i < values_per_thread; ++i) {
        const int col = lane + i * WARP_SIZE;
        active[i] = col < ncols;
        values[i] = active[i] ? src[row * ncols + col] : -INFINITY;
        if (__isnanf(values[i])) {
            values[i] = -FLT_MAX;
        }
    }

    for (int rank = 0; rank < k; ++rank) {
        float max_val = -INFINITY;
        int   max_col = INT_MAX;

#pragma unroll
        for (int i = 0; i < values_per_thread; ++i) {
            const int col = lane + i * WARP_SIZE;
            if (active[i] && (max_col == INT_MAX || values[i] > max_val ||
                    (values[i] == max_val && col < max_col))) {
                max_val = values[i];
                max_col = col;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            const float other_val = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
            const int   other_col = __shfl_xor_sync(0xFFFFFFFF, max_col, mask, WARP_SIZE);
            if (other_col != INT_MAX && (max_col == INT_MAX || other_val > max_val ||
                    (other_val == max_val && other_col < max_col))) {
                max_val = other_val;
                max_col = other_col;
            }
        }

        if (lane == 0) {
            dst[row * k + rank] = max_col;
        }
        if (max_col % WARP_SIZE == lane) {
            active[max_col / WARP_SIZE] = false;
        }
    }
}

static bool top_k_f32_i32_cuda_ordered(
        const float * src, int * dst, const int ncols, const int nrows, const int k, cudaStream_t stream) {
    if (k > WARP_SIZE || k > ncols) {
        return false;
    }

    constexpr int rows_per_block = 4;
    const dim3 block_dims(WARP_SIZE, rows_per_block, 1);
    const dim3 grid_dims((nrows + rows_per_block - 1) / rows_per_block, 1, 1);

#define GGML_CUDA_TOP_K_CASE(N) \
    case N: \
        top_k_f32_i32_cuda<N><<<grid_dims, block_dims, 0, stream>>>(src, dst, nrows, k); \
        return true

    switch (ncols) {
        GGML_CUDA_TOP_K_CASE(1);
        GGML_CUDA_TOP_K_CASE(2);
        GGML_CUDA_TOP_K_CASE(4);
        GGML_CUDA_TOP_K_CASE(8);
        GGML_CUDA_TOP_K_CASE(16);
        GGML_CUDA_TOP_K_CASE(32);
        GGML_CUDA_TOP_K_CASE(64);
        GGML_CUDA_TOP_K_CASE(128);
        GGML_CUDA_TOP_K_CASE(256);
        GGML_CUDA_TOP_K_CASE(512);
        default: return false;
    }

#undef GGML_CUDA_TOP_K_CASE
}

#ifndef CUB_TOP_K_AVAILABLE
// Large rows with small k (e.g. sampling over the vocabulary): every warp selects the k best of
// its part of a slice, the lists are merged per block and then across blocks. Ranking is
// (value desc, column asc), so ties resolve to the lower column.
static constexpr int top_k_large_nthreads = 256;
static constexpr int top_k_large_nwarps   = top_k_large_nthreads/WARP_SIZE;
static constexpr int top_k_large_nblocks  = 64;

static __device__ __forceinline__ bool top_k_large_before(float v0, int c0, float v1, int c1) {
    return c0 != INT_MAX && (c1 == INT_MAX || v0 > v1 || (v0 == v1 && c0 < c1));
}

static __device__ __forceinline__ void top_k_large_warp_max(float & v, int & c, int & l) {
#pragma unroll
    for (int mask = WARP_SIZE/2; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFF, v, mask, WARP_SIZE);
        const int   oc = __shfl_xor_sync(0xFFFFFFFF, c, mask, WARP_SIZE);
        const int   ol = __shfl_xor_sync(0xFFFFFFFF, l, mask, WARP_SIZE);
        if (top_k_large_before(ov, oc, v, c)) {
            v = ov;
            c = oc;
            l = ol;
        }
    }
}

// one warp merges nl <= 2*WARP_SIZE sorted lists of length k (stride k) into the k best
static __device__ __forceinline__ void top_k_large_merge(
        const float * lv, const int * lc, const int nl, const int k, float * out_v, int * out_c) {
    const int lane = threadIdx.x % WARP_SIZE;
    int h0 = 0;
    int h1 = 0;
    for (int r = 0; r < k; ++r) {
        float v = -INFINITY;
        int   c = INT_MAX;
        int   l = -1;
        if (lane < nl && h0 < k) {
            v = lv[lane*k + h0];
            c = lc[lane*k + h0];
            l = lane;
        }
        if (lane + WARP_SIZE < nl && h1 < k) {
            const float v1 = lv[(lane + WARP_SIZE)*k + h1];
            const int   c1 = lc[(lane + WARP_SIZE)*k + h1];
            if (top_k_large_before(v1, c1, v, c)) {
                v = v1;
                c = c1;
                l = lane + WARP_SIZE;
            }
        }
        top_k_large_warp_max(v, c, l);
        h0 += l == lane;
        h1 += l == lane + WARP_SIZE;
        if (lane == 0) {
            if (out_v) {
                out_v[r] = v;
            }
            out_c[r] = c;
        }
    }
}

static __global__ void top_k_large_pass1(const float * src, float * tmp_v, int * tmp_c, const int ncols, const int k) {
    extern __shared__ float slice[];
    __shared__ float wl_v[top_k_large_nwarps*WARP_SIZE];
    __shared__ int   wl_c[top_k_large_nwarps*WARP_SIZE];
    const int row   = blockIdx.y;
    const int chunk = (ncols + gridDim.x - 1) / gridDim.x;
    const int c0    = blockIdx.x * chunk;
    const int n     = max(0, min(chunk, ncols - c0));
    const float * x = src + (int64_t) row * ncols + c0;
    for (int i = threadIdx.x; i < n; i += top_k_large_nthreads) {
        const float v = x[i];
        slice[i] = isnan(v) ? -FLT_MAX : v;
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int sub  = (n + top_k_large_nwarps - 1) / top_k_large_nwarps;
    const int i0   = warp*sub;
    const int i1   = min(n, i0 + sub);
    float pv = INFINITY;
    int   pc = -1;
    for (int r = 0; r < k; ++r) {
        float v = -INFINITY;
        int   c = INT_MAX;
        for (int i = i0 + lane; i < i1; i += WARP_SIZE) {
            const float vi = slice[i];
            const int   ci = c0 + i;
            if ((vi < pv || (vi == pv && ci > pc)) && top_k_large_before(vi, ci, v, c)) {
                v = vi;
                c = ci;
            }
        }
        int l = 0;
        top_k_large_warp_max(v, c, l);
        if (lane == 0) {
            wl_v[warp*k + r] = v;
            wl_c[warp*k + r] = c;
        }
        pv = v;
        pc = c;
    }
    __syncthreads();
    if (warp == 0) {
        const int64_t o = ((int64_t) row * gridDim.x + blockIdx.x) * k;
        top_k_large_merge(wl_v, wl_c, top_k_large_nwarps, k, tmp_v + o, tmp_c + o);
    }
}

static __global__ void top_k_large_pass2(const float * tmp_v, const int * tmp_c, int * dst, const int nl, const int k) {
    __shared__ float lv[2*WARP_SIZE*WARP_SIZE];
    __shared__ int   lc[2*WARP_SIZE*WARP_SIZE];
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < nl*k; i += WARP_SIZE) {
        lv[i] = tmp_v[(int64_t) row*nl*k + i];
        lc[i] = tmp_c[(int64_t) row*nl*k + i];
    }
    __syncwarp();
    top_k_large_merge(lv, lc, nl, k, nullptr, dst + (int64_t) row*k);
}

// GGML_CUDA_TOP_K_LARGE: rows from this many columns use the two-pass kernel for k <= 32 (0 = off)
static bool top_k_f32_i32_cuda_large(ggml_cuda_pool & pool, const float * src, int * dst, const int ncols,
        const int nrows, const int k, cudaStream_t stream) {
    static const int min_cols = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_LARGE");
        return e ? atoi(e) : 4096;
    }();
    if (min_cols <= 0 || ncols < min_cols || k > WARP_SIZE || nrows > 65535) {
        return false;
    }
    // slices of at least 2*k and at most 8192 columns, at most 2*WARP_SIZE lists to merge
    const int nblocks = std::max((ncols + 8191) / 8192, std::min(top_k_large_nblocks, ncols / (2*k)));
    const int chunk   = (ncols + nblocks - 1) / nblocks;
    if (nblocks < 1 || nblocks > 2*WARP_SIZE) {
        return false;
    }
    ggml_cuda_pool_alloc<float> tmp_v(pool, (size_t) nrows*nblocks*k);
    ggml_cuda_pool_alloc<int>   tmp_c(pool, (size_t) nrows*nblocks*k);
    top_k_large_pass1<<<dim3(nblocks, nrows), top_k_large_nthreads, chunk*sizeof(float), stream>>>(
        src, tmp_v.get(), tmp_c.get(), ncols, k);
    top_k_large_pass2<<<nrows, WARP_SIZE, 0, stream>>>(tmp_v.get(), tmp_c.get(), dst, nblocks, k);
    return true;
}
#endif // CUB_TOP_K_AVAILABLE

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#endif                            // CUB_TOP_K_AVAILABLE

// Radix select for rows too long for the bitonic sort (ncols > 1024) when CUB DeviceTopK is missing: one block
// per row finds the k-th largest key with four 8-bit histogram passes, then compacts the indices (unordered, as
// ggml_top_k allows). No temporary memory, where the argsort fallback needs pool buffers that grow with the row
// count (QSA scores of a 64k-context prefill ran the device out of memory).
// GGML_CUDA_TOPK_RADIX: 1 (default) on, 0 uses the argsort fallback.
// GGML_CUDA_TOPK_RADIX_ORDERED: 1 (default) compacts in a fixed order (by thread, then by column), so equal inputs give
// equal outputs; 0 compacts with atomic counters, where the order (and the choice among keys equal to the threshold)
// changes from run to run.
// A consumer that gathers rows by these indices (QSA gather) then sums in another order each time.
static __device__ __forceinline__ unsigned int top_k_radix_key(const float v) {
    const unsigned int u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u); // larger float -> larger key
}

// Exclusive prefix sum of v over the block's threads in thread order: a shuffle scan inside each warp and the warp
// totals in s_warp (NT/32 entries). All threads of the block must call it.
template <int NT>
static __device__ __forceinline__ int top_k_block_scan(const int v, int * s_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int inc = v;
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, inc, d);
        if (lane >= d) {
            inc += up;
        }
    }
    if (lane == 31) {
        s_warp[warp] = inc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int w = 0; w < NT / 32; ++w) {
            const int t = s_warp[w];
            s_warp[w] = acc;
            acc += t;
        }
    }
    __syncthreads();
    return s_warp[warp] + inc - v;
}

template <int NT>
static __global__ void top_k_f32_i32_radix(const float * src, int * dst, const int ncols, const int k, const bool ordered) {
    const int     tid = threadIdx.x;
    const float * x   = src + (int64_t) blockIdx.x * ncols;
    int         * out = dst + (int64_t) blockIdx.x * k;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_prefix;
    __shared__ unsigned int s_mask;
    __shared__ int          s_need; // elements equal to the threshold that are still to take
    __shared__ int          s_gt;
    __shared__ int          s_eq;
    __shared__ int          s_w_gt[NT / 32]; // ordered: scan of the keys above the threshold
    __shared__ int          s_w_eq[NT / 32]; // ordered: scan of the keys equal to it

    // ordered: thread t owns the columns t, t + NT, ... and counts them in the last pass
    int          c_gt  = 0; // own keys above the threshold's bucket of the last pass
    unsigned int c_in  = 0; // own keys in that bucket
    unsigned int c_low = 0; // the low bytes of the first four of them

    if (tid == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_need   = k;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) {
            hist[i] = 0;
        }
        __syncthreads();
        const unsigned int prefix = s_prefix;
        const unsigned int mask   = s_mask;
        const bool         count  = ordered && shift == 0;
        for (int i = tid; i < ncols; i += NT) {
            const unsigned int key = top_k_radix_key(x[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                if (count) {
                    if (c_in < 4) {
                        c_low |= (key & 0xFFu) << (8 * c_in);
                    }
                    c_in++;
                }
            } else if (count && (key & mask) > prefix) {
                c_gt++;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int          need = s_need;
            unsigned int cum  = 0;
            int          b    = 255;
            for (; b > 0; --b) {
                if (cum + hist[b] >= (unsigned int) need) {
                    break;
                }
                cum += hist[b];
            }
            s_prefix = prefix | ((unsigned int) b << shift);
            s_mask   = mask | (0xFFu << shift);
            s_need   = need - (int) cum;
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_gt = 0;
        s_eq = 0;
    }
    __syncthreads();

    const unsigned int thr  = s_prefix;
    const int          need = s_need;      // taken from the keys equal to thr
    const int          n_gt = k - need;    // keys above thr, all taken

    if (ordered) {
        // The output order is by thread, then by column. Of the keys equal to thr the first ones in that order are taken.
        int c_eq = 0;
        if (c_in <= 4) {
            const unsigned int b = thr & 0xFFu;
            for (unsigned int j = 0; j < c_in; ++j) {
                const unsigned int low = (c_low >> (8 * j)) & 0xFFu;
                c_gt += low > b;
                c_eq += low == b;
            }
        } else {
            // many keys next to the threshold (equal scores): look at the own columns again
            for (int i = tid; i < ncols; i += NT) {
                const unsigned int key = top_k_radix_key(x[i]);
                if ((key & 0xFFFFFF00u) == (thr & 0xFFFFFF00u)) {
                    c_gt += key > thr;
                    c_eq += key == thr;
                }
            }
        }
        const int gt_before = top_k_block_scan<NT>(c_gt, s_w_gt);
        const int eq_before = top_k_block_scan<NT>(c_eq, s_w_eq);
        int take = max(0, min(c_eq, need - eq_before));
        int o    = gt_before + min(eq_before, need);
        if (c_gt + take == 0) {
            return;
        }
        for (int i = tid; i < ncols; i += NT) {
            const unsigned int key = top_k_radix_key(x[i]);
            if (key > thr) {
                out[o++] = i;
            } else if (key == thr && take > 0) {
                out[o++] = i;
                take--;
            }
        }
        return;
    }

    for (int i = tid; i < ncols; i += NT) {
        const unsigned int key = top_k_radix_key(x[i]);
        if (key > thr) {
            out[atomicAdd(&s_gt, 1)] = i;
        } else if (key == thr) {
            const int e = atomicAdd(&s_eq, 1);
            if (e < need) {
                out[n_gt + e] = i;
            }
        }
    }
}

static bool top_k_f32_i32_cuda_radix(const float * src, int * dst, const int64_t ncols, const int64_t nrows, const int64_t k,
                                     cudaStream_t stream) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_TOPK_RADIX");
        return !(e && e[0] == '0');
    }();
    if (!enabled || ncols <= 1024 || k > ncols || ncols > INT_MAX || nrows > INT_MAX) {
        return false;
    }
    static const bool ordered = [] {
        const char * e = getenv("GGML_CUDA_TOPK_RADIX_ORDERED");
        return !(e && e[0] == '0');
    }();
    constexpr int NT = 512;
    top_k_f32_i32_radix<NT><<<(unsigned int) nrows, NT, 0, stream>>>(src, dst, (int) ncols, (int) k, ordered);
    return true;
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Switch to `DeviceSegmentedTopK` for multi-row TopK once implemented
    // https://github.com/NVIDIA/cccl/issues/6391
    // TODO: investigate if there exists a point where parallelized argsort is faster than sequential top-k
    for (int i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#else  // CUB_TOP_K_AVAILABLE
    if (top_k_f32_i32_cuda_ordered(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (top_k_f32_i32_cuda_large(pool, src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (top_k_f32_i32_cuda_radix(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
#if defined(GGML_CUDA_USE_CUB)
    // Fall back to argsort + copy
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_bitonic    = shared_mem <= max_shared_mem && ncols <= 1024;
    const int    chunk_nrows    = argsort_f32_i32_cuda_cub_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * chunk_nrows);
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        if (use_bitonic) {
            argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_cub(pool, src0_d, tmp_dst, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src0_d += ncols * iter_nrows;
        dst_d  += k     * iter_nrows;
    }
#else                             // GGML_CUDA_USE_CUB
    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, ncols * nrows);
    int *                     tmp_dst = temp_dst_alloc.get();
    argsort_f32_i32_cuda_bitonic(src0_d, tmp_dst, ncols, nrows, GGML_SORT_ORDER_DESC, stream);
    CUDA_CHECK(cudaMemcpy2DAsync(dst_d, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), nrows,
                                 cudaMemcpyDeviceToDevice, stream));
#endif
#endif  // CUB_TOP_K_AVAILABLE
}
