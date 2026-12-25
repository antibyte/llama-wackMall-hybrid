#include "mmvq.cuh"
#include "graph-fusion.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

// fallback is used when the variable is unset. "0" uses the default launch parameters.
// Q4_K=2, Q6_K=2 and Q8_0=4 are the 1660 Ti one-token winners.
static int get_rows_override(const char * name, int fallback, bool allow_two = true) {
    const char * env = std::getenv(name);
    if (!env || !env[0]) {
        return fallback;
    }
    const int parsed = std::atoi(env);
    if (parsed == 0 || parsed == 1 || (parsed == 2 && allow_two) || parsed == 4) {
        return parsed;
    }
    std::fprintf(stderr, "ggml_cuda: ignoring invalid %s='%s' (expected %s)\n", name, env, allow_two ? "0, 1, 2, or 4" : "0, 1, or 4");
    return fallback;
}

static int get_q8_0_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q8_NCOLS1_ROWS", 4);
    }();
    return value;
}

static int get_q8_0_fused_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q8_FUSED_NCOLS1_ROWS", 0);
    }();
    return value;
}

static int get_q8_0_ncols2_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q8_NCOLS2_ROWS", 0);
    }();
    return value;
}

static int get_q8_0_ncols3_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q8_NCOLS3_ROWS", 0);
    }();
    return value;
}

static int get_q8_0_ncols5_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q8_NCOLS5_ROWS", 0, false);
    }();
    return value;
}

static int get_q3_k_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q3_K_NCOLS1_ROWS", 0);
    }();
    return value;
}

static int get_q4_k_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q4_K_NCOLS1_ROWS", 2);
    }();
    return value;
}

static int get_q5_k_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q5_K_NCOLS1_ROWS", 0);
    }();
    return value;
}

static int get_q6_k_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q6_K_NCOLS1_ROWS", 2);
    }();
    return value;
}

// GGML_CUDA_MMVQ_Q6_K_NCOLS1_ROWS4_MIN=N (default 0 = off): matrices with at least N rows take 4 rows per block. Fewer
// blocks start faster, but a small matrix then leaves too many SMs idle at its end.
static int get_q6_k_ncols1_rows4_min() {
    static const int value = [] {
        const char * env = std::getenv("GGML_CUDA_MMVQ_Q6_K_NCOLS1_ROWS4_MIN");
        return env != nullptr && std::atoi(env) > 0 ? std::atoi(env) : INT_MAX;
    }();
    return value;
}

// MUL_MAT_ID: routed Q6_K experts. With K=512 (Ling down_exps) one row per block holds two
// superblocks, so the block overhead dominates (143 GB/s). 0 keeps one row per block.
static int get_q6_k_ids_ncols1_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q6_K_IDS_NCOLS1_ROWS", 0);
    }();
    return value;
}

static int get_q6_k_ncols3_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q6_K_NCOLS3_ROWS", 0);
    }();
    return value;
}

static int get_q6_k_ncols4_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_Q6_K_NCOLS4_ROWS", 4, false);
    }();
    return value;
}

static int get_moe_fused_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_MOE_FUSED_ROWS", 0);
    }();
    return value;
}

static int get_moe_plain_rows_override() {
    static const int value = [] {
        return get_rows_override("GGML_CUDA_MMVQ_MOE_PLAIN_ROWS", 0);
    }();
    return value;
}

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
#ifdef GGML_CUDA_PASCAL_MMVQ_TUNING
    MMVQ_PARAMETERS_PASCAL_DP4A,
#endif
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif defined(GGML_CUDA_PASCAL_MMVQ_TUNING) && defined(__CUDA_ARCH__) && \
        __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && arch >= GGML_CUDA_CC_TURING && arch < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
#ifdef GGML_CUDA_PASCAL_MMVQ_TUNING
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && arch >= GGML_CUDA_CC_DP4A && arch < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
#endif
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// Turing, 2..8 columns: rows of a few blocks make the cross-warp reduction dominate,
// so one warp handles a group of rows over the full K. 0 keeps the generic table.
static constexpr __host__ __device__ int mmvq_turing_multi_col_rows(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return 8;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return 4;
        default:
            return 0;
    }
}

// Turing, one column with small K: one warp per block, 8 rows per warp instead of
// one active warp out of nwarps.
static constexpr int mmvq_turing_small_k_rows = 8;

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC
#ifdef GGML_CUDA_PASCAL_MMVQ_TUNING
            || table_id == MMVQ_PARAMETERS_PASCAL_DP4A
#endif
            ) {
#ifdef GGML_CUDA_PASCAL_MMVQ_TUNING
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
#endif
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1 && small_k) {
            return 1;
        }
        if (ncols_dst >= 2 && ncols_dst <= 8 && mmvq_turing_multi_col_rows(type) > 0) {
            return 1;
        }
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1 && small_k) {
            return mmvq_turing_small_k_rows;
        }
        if (ncols_dst >= 2 && ncols_dst <= 8 && mmvq_turing_multi_col_rows(type) > 0) {
            return mmvq_turing_multi_col_rows(type);
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC
#ifdef GGML_CUDA_PASCAL_MMVQ_TUNING
            || table_id == MMVQ_PARAMETERS_PASCAL_DP4A
#endif
            || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// Planned output epilogues of one row, see ggml_cuda_mm_epilogue. One kernel variant per kind: the code of another
// kind in the same kernel slows the dot product down even when it never runs (Q6_K experts 21.9 -> 26.2 us).
// The inputs are loaded before the dot product, then applied to the finished value. Each kind is written as the
// kernel it replaces computes it: bin_bcast mul, unary_gated_op_kernel with sigmoid, ssm_conv_concat_f32.
enum mmv_epilogue_kind {
    MMV_EPILOGUE_NONE   = 0,
    MMV_EPILOGUE_WEIGHT = 1,
    MMV_EPILOGUE_GATE   = 2,
    MMV_EPILOGUE_CONV   = 3,
    MMV_EPILOGUE_BIAS   = 4,
    MMV_EPILOGUE_SUM    = 5,
    // only for the types of ggml_cuda_mmvq_more_epilogues
    MMV_EPILOGUE_CONV_PART = 6,
    MMV_EPILOGUE_SCALE     = 7,
    MMV_EPILOGUE_SCALE_ADD = 8,
    MMV_EPILOGUE_RELU_SQR  = 9,
};

static mmv_epilogue_kind mmv_epilogue_kind_of(const ggml_cuda_mm_epilogue & epi) {
    if (epi.out_scale != nullptr) {
        return epi.bias != nullptr ? MMV_EPILOGUE_SCALE_ADD : MMV_EPILOGUE_SCALE;
    }
    if (epi.relu_sqr) {
        return MMV_EPILOGUE_RELU_SQR;
    }
    if (epi.conv_w != nullptr && epi.conv_rows != 0) {
        return MMV_EPILOGUE_CONV_PART;
    }
    return epi.conv_w != nullptr ? MMV_EPILOGUE_CONV : epi.out_mul != nullptr ? MMV_EPILOGUE_GATE :
           epi.chan_weight != nullptr ? MMV_EPILOGUE_WEIGHT : epi.sum_src != nullptr ? MMV_EPILOGUE_SUM :
           epi.bias != nullptr ? MMV_EPILOGUE_BIAS : MMV_EPILOGUE_NONE;
}

// each kind is one more variant of the kernel, so keep the rare ones to the types that models use for such matrices
static constexpr bool mmv_more_epilogues(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0;
}

bool ggml_cuda_mmvq_more_epilogues(ggml_type type) {
    return mmv_more_epilogues(type);
}

struct mmv_epilogue_inputs {
    float m;              // expert weight, gate factor or bias
    float f;              // scale
    float w0, w1, w2, w3; // conv kernel
    float x0, x1, x2;     // conv state
};

template <int kind>
static __device__ __forceinline__ void mmv_fusion_epilogue_load(
        const ggml_cuda_mm_epilogue & epi, const uint32_t row, const uint32_t channel, mmv_epilogue_inputs & in) {
    if constexpr (kind == MMV_EPILOGUE_WEIGHT) {
        in.m = epi.chan_weight[channel];
    } else if constexpr (kind == MMV_EPILOGUE_GATE) {
        in.m = epi.out_mul[row];
    } else if constexpr (kind == MMV_EPILOGUE_BIAS) {
        in.m = epi.bias[row];
    } else if constexpr (kind == MMV_EPILOGUE_SCALE || kind == MMV_EPILOGUE_SCALE_ADD) {
        in.f = epi.out_scale[row];
        if constexpr (kind == MMV_EPILOGUE_SCALE_ADD) {
            in.m = epi.bias[row];
        }
    } else if constexpr (kind == MMV_EPILOGUE_SUM) {
        // as the fused add kernel folds its operands
        float sum = epi.sum_src[row];
#pragma unroll
        for (int k = 1; k < 8; k++) {
            sum = sum + epi.sum_src[k * epi.sum_stride + row];
        }
        in.m = sum;
    } else if constexpr (kind == MMV_EPILOGUE_CONV || kind == MMV_EPILOGUE_CONV_PART) {
        if (kind == MMV_EPILOGUE_CONV_PART && row >= epi.conv_rows) {
            return;
        }
        const float * w = epi.conv_w + 4 * row;
        const float * s = epi.conv_state + (epi.conv_ids != nullptr ? (int64_t) epi.conv_ids[0] * epi.conv_row_stride : 0) + 3 * row;
        in.w0 = w[0];
        in.w1 = w[1];
        in.w2 = w[2];
        in.w3 = w[3];
        in.x0 = s[0];
        in.x1 = s[1];
        in.x2 = s[2];
    }
    GGML_UNUSED_VARS(epi, row, channel, in);
}

template <int kind>
static __device__ __forceinline__ float mmv_fusion_epilogue(
        const ggml_cuda_mm_epilogue & epi, const mmv_epilogue_inputs & in, float result, const uint32_t row) {
    if constexpr (kind == MMV_EPILOGUE_WEIGHT) {
        result = result * in.m;
    } else if constexpr (kind == MMV_EPILOGUE_GATE) {
        result = (1.0f / (1.0f + expf(-result))) * in.m;
    } else if constexpr (kind == MMV_EPILOGUE_BIAS || kind == MMV_EPILOGUE_SUM) {
        result += in.m;
    } else if constexpr (kind == MMV_EPILOGUE_SCALE || kind == MMV_EPILOGUE_SCALE_ADD) {
        // not contracted with the add: the two kernels round in between
        result = __fmul_rn(result, in.f);
        if constexpr (kind == MMV_EPILOGUE_SCALE_ADD) {
            result = in.m + result;
        }
    } else if constexpr (kind == MMV_EPILOGUE_RELU_SQR) {
        const float r = fmaxf(result, 0.0f);
        result = r * r;
    } else if constexpr (kind == MMV_EPILOGUE_CONV || kind == MMV_EPILOGUE_CONV_PART) {
        if (kind == MMV_EPILOGUE_CONV_PART && row >= epi.conv_rows) {
            return result;
        }
        const float x3 = result;
        const float bv = 0.0f;
        float sumf = 0.0f;
        sumf += in.x0 * in.w0;
        sumf += in.x1 * in.w1;
        sumf += in.x2 * in.w2;
        sumf += x3 * in.w3;
        sumf += bv;
        // scalars and a fixed trip count: an indexed local array would put every thread of the kernel on the stack
#pragma unroll
        for (int k = 0; k < 2; k++) {
            if (epi.conv_dst[k] != nullptr) {
                float *    state = epi.conv_dst[k] + 3 * row;
                const bool shift = epi.conv_dst_col[k] != 0;
                state[0] = shift ? in.x1 : in.x0;
                state[1] = shift ? in.x2 : in.x1;
                state[2] = shift ? x3 : in.x2;
            }
        }
        result = epi.conv_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
    GGML_UNUSED_VARS(epi, in, row);
    return result;
}

// epilogue: plain matvec (no gate / bias fusion, whose kernel is slower) plus one kind of fusion.epi on each finished row
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, int rows_per_block_override = 0,
          int epilogue = MMV_EPILOGUE_NONE>
__launch_bounds__(
        calc_nwarps(type, ncols_dst, get_device_table_id(), small_k)*ggml_cuda_get_physical_warp_size(),
        (type == GGML_TYPE_Q4_K && ncols_dst == 1) ? 2 : 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k);
    constexpr int rows_per_cuda_block = rows_per_block_override > 0 ? rows_per_block_override :
            calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    // Load ids before pdl_sync so sentinel work can exit without the barrier.
    channel_x  = ncols_dst == 1 && ids ? ids[channel_dst]                     : 0;
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    // Expert-tier sentinel: cold experts map to a zeroed weight slot. The math
    // result is zero, so skip the quantized load/dot and write zeros.
    if (ids && ggml_cuda_mul_mat_id_is_skipped((int32_t) channel_x, fusion.skip_slot)) {
        if (threadIdx.y == 0) {
            float * dst_row = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                        dst_row[j*stride_col_dst + i] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    ggml_cuda_pdl_sync();
    if (!(ncols_dst == 1 && ids)) {
        channel_x  = fastdiv(channel_dst, channel_ratio);
        channel_y  = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    [[maybe_unused]] mmv_epilogue_inputs epi_in = {};
    if constexpr (epilogue != MMV_EPILOGUE_NONE) {
        // only the thread that writes the row
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            mmv_fusion_epilogue_load<epilogue>(fusion.epi, row0 + threadIdx.x, channel_dst, epi_in);
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if constexpr (nwarps > 1) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                if constexpr (epilogue != MMV_EPILOGUE_NONE) {
                    result = mmv_fusion_epilogue<epilogue>(fusion.epi, epi_in, result, row0 + i);
                }
                if constexpr (epilogue == MMV_EPILOGUE_CONV_PART) {
                    if (row0 + i < fusion.epi.conv_rows) {
                        fusion.epi.conv_out[row0 + i] = result;
                        continue;
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    if (ids && ggml_cuda_mul_mat_id_is_skipped((int32_t) channel_x, fusion.skip_slot)) {
        if (threadIdx.x < c_rows_per_block &&
                (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    ggml_cuda_pdl_sync();

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;
    const void * vgate = has_fusion ? fusion.gate : nullptr;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const float gate = tmp_gate[threadIdx.x];
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    result *= ggml_cuda_op_silu_single(gate);
                    break;
                case GGML_GLU_OP_GEGLU:
                    result *= ggml_cuda_op_gelu_single(gate);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    result = ggml_cuda_op_swiglu_oai_single(gate, result);
                    break;
                default:
                    result *= gate;
                    break;
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, int rows_per_block_override = 0>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        const mmv_epilogue_kind kind = mmv_epilogue_kind_of(fusion.epi);
        if (kind != MMV_EPILOGUE_NONE) {
            GGML_ASSERT(!has_fusion && "epilogues are planned for plain matvecs only");
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            const auto launch = [&](auto kind_c) {
                ggml_cuda_kernel_launch(
                     mul_mat_vec_q<type, c_ncols_dst, false, small_k, rows_per_block_override, decltype(kind_c)::value>, launch_params,
                     vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                     channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                     sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            };
            if constexpr (mmv_more_epilogues(type)) {
                switch (kind) {
                    case MMV_EPILOGUE_CONV_PART: launch(std::integral_constant<int, MMV_EPILOGUE_CONV_PART>{}); return;
                    case MMV_EPILOGUE_SCALE:     launch(std::integral_constant<int, MMV_EPILOGUE_SCALE>{});     return;
                    case MMV_EPILOGUE_SCALE_ADD: launch(std::integral_constant<int, MMV_EPILOGUE_SCALE_ADD>{}); return;
                    case MMV_EPILOGUE_RELU_SQR:  launch(std::integral_constant<int, MMV_EPILOGUE_RELU_SQR>{});  return;
                    default: break;
                }
            }
            GGML_ASSERT(kind <= MMV_EPILOGUE_SUM && "epilogue planned for a type without it");
            switch (kind) {
                case MMV_EPILOGUE_WEIGHT: launch(std::integral_constant<int, MMV_EPILOGUE_WEIGHT>{}); break;
                case MMV_EPILOGUE_GATE:   launch(std::integral_constant<int, MMV_EPILOGUE_GATE>{});   break;
                case MMV_EPILOGUE_BIAS:   launch(std::integral_constant<int, MMV_EPILOGUE_BIAS>{});   break;
                case MMV_EPILOGUE_SUM:    launch(std::integral_constant<int, MMV_EPILOGUE_SUM>{});    break;
                default:                  launch(std::integral_constant<int, MMV_EPILOGUE_CONV>{});   break;
            }
            return;
        }
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, rows_per_block_override>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, rows_per_block_override>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type, bool has_fusion, int rows_per_block>
static void mul_mat_vec_q_moe_launch_rows(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst);
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, has_fusion>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        ncols_dst, ids_stride);
}

template <ggml_type type, bool has_fusion>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const int rows_override = has_fusion ? get_moe_fused_rows_override() : get_moe_plain_rows_override();
    if (rows_override != 0 && rows_override != 2) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(stderr,
                    "ggml_cuda: %s multi-token MoE MMVQ rows/block override active: %d (default 2)\n",
                    has_fusion ? "fused" : "plain", rows_override);
        }
    }
    switch (rows_override) {
        case 1:
            mul_mat_vec_q_moe_launch_rows<type, has_fusion, 1>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
            break;
        case 4:
            mul_mat_vec_q_moe_launch_rows<type, has_fusion, 4>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
            break;
        case 0:
        case 2:
        default:
            mul_mat_vec_q_moe_launch_rows<type, has_fusion, 2>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
            break;
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr                   = get_vdr_mmvq(type);
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            // GGML_CUDA_MMVQ_IQ3_SMALL_K=1 (default 0): IQ3_XXS/IQ3_S take the small-K layout too. With K = 2304 a row has
            // only 9 super-blocks, so 7 of the 16 per-iteration blocks of the 4-warp layout stay idle (Inkling's hot experts).
            static const bool iq3_small_k = getenv("GGML_CUDA_MMVQ_IQ3_SMALL_K") != nullptr && atoi(getenv("GGML_CUDA_MMVQ_IQ3_SMALL_K")) != 0;
            if (ncols_dst == 1 && !iq3_small_k &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    if (has_ids && ncols_dst > 1) {
        const bool has_fusion = fusion.gate != nullptr;
        if (has_fusion) {
            GGML_ASSERT(fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                    fusion.x_scale == nullptr && fusion.gate_scale == nullptr);
            mul_mat_vec_q_moe_launch<type, true>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        } else {
            mul_mat_vec_q_moe_launch<type, false>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        }
        return;
    }

    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

            bool use_small_k = should_use_small_k(c_ncols_dst);

            int rows_override = 0;
            const char * rows_override_name = nullptr;
            if constexpr (type == GGML_TYPE_Q3_K) {
                // Include MUL_MAT_ID: LFM APEX routed Q3_K is the decode hot path.
                rows_override = !use_small_k ? get_q3_k_ncols1_rows_override() : 0;
                rows_override_name = "Q3_K";
            } else if constexpr (type == GGML_TYPE_Q4_K) {
                // Include MUL_MAT_ID: Ling routed Q4_K is the decode hot path.
                rows_override = !use_small_k ? get_q4_k_ncols1_rows_override() : 0;
                rows_override_name = "Q4_K";
            } else if constexpr (type == GGML_TYPE_Q5_K) {
                rows_override = !use_small_k ? get_q5_k_ncols1_rows_override() : 0;
                rows_override_name = "Q5_K";
            } else if constexpr (type == GGML_TYPE_Q6_K) {
                rows_override = use_small_k ? 0 : !ids ? get_q6_k_ncols1_rows_override() : get_q6_k_ids_ncols1_rows_override();
                if (!use_small_k && !ids && !has_fusion && nrows_x >= get_q6_k_ncols1_rows4_min()) {
                    rows_override = 4;
                }
                rows_override_name = "Q6_K";
            } else if constexpr (type == GGML_TYPE_Q8_0) {
                rows_override = !ids && !has_fusion && !use_small_k ? get_q8_0_ncols1_rows_override() : 0;
                rows_override_name = "Q8_0";
                if (!ids && has_fusion && !use_small_k && table_id == MMVQ_PARAMETERS_TURING) {
                    rows_override = get_q8_0_fused_ncols1_rows_override();
                    rows_override_name = "Q8_0 fused";
                    // The dot loads cover complete row groups.
                    if (rows_override > 1 && nrows_x % rows_override != 0) {
                        rows_override = 0;
                    }
                }
            }
            if (rows_override == 2 || rows_override == 4) {
                const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
                const dim3 block_nums((nrows_x + rows_override - 1)/rows_override,
                        nchannels_dst, nsamples_dst);
                const dim3 block_dims(warp_size, nwarps, 1);
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true)) {
                    std::fprintf(stderr,
                            "ggml_cuda: %s ncols=1 MMVQ rows/block %d\n",
                            rows_override_name, rows_override);
                }
                if (rows_override == 2) {
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 2>(
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                        stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        block_nums, block_dims, 0, ids_stride, stream);
                } else {
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 4>(
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                        stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                        block_nums, block_dims, 0, ids_stride, stream);
                }
                break;
            }

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            if constexpr (type == GGML_TYPE_Q8_0) {
                const int requested = !ids ? get_q8_0_ncols2_rows_override() : 0;
                int rows_override = requested;
                if (!ids && table_id == MMVQ_PARAMETERS_TURING) {
                    // Give narrow projections such as Qwen4's 260-row HC down more blocks.
                    if (requested == 0 && nrows_x <= 512 && ncols_x >= 4096) {
                        rows_override = 1;
                    } else if (requested == 0 && ncols_x <= 256) {
                        rows_override = 4;
                    }
                    // The dot loads cover full row groups, even when the stores are masked.
                    const int rows = rows_override == 1 || rows_override == 4 ? rows_override : mmvq_turing_multi_col_rows(type);
                    if (nrows_x % rows != 0) {
                        rows_override = 1;
                    }
                }
                if (rows_override == 1 || rows_override == 4) {
                    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
                    const dim3 block_nums((nrows_x + rows_override - 1)/rows_override,
                            nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nwarps, 1);
                    static std::atomic<bool> logged{false};
                    if (requested != 0 && !logged.exchange(true)) {
                        std::fprintf(stderr,
                                "ggml_cuda: Q8_0 ncols=2 MMVQ rows/block override active: %d\n",
                                rows_override);
                    }
                    if (rows_override == 1) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 1>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    } else {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 4>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    }
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            if constexpr (type == GGML_TYPE_Q6_K) {
                const int rows_override = !ids && !has_fusion ? get_q6_k_ncols3_rows_override() : 0;
                if (rows_override == 1 || rows_override == 4) {
                    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
                    const dim3 block_nums((nrows_x + rows_override - 1)/rows_override,
                            nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nwarps, 1);
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true)) {
                        std::fprintf(stderr,
                                "ggml_cuda: Q6_K ncols=3 MMVQ rows/block override active: %d (default 2)\n",
                                rows_override);
                    }
                    if (rows_override == 1) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 1>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    } else {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 4>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    }
                    break;
                }
            }
            if constexpr (type == GGML_TYPE_Q8_0) {
                const int rows_override = !ids ? get_q8_0_ncols3_rows_override() : 0;
                if (rows_override == 1 || rows_override == 4) {
                    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
                    const dim3 block_nums((nrows_x + rows_override - 1)/rows_override,
                            nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nwarps, 1);
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true)) {
                        std::fprintf(stderr,
                                "ggml_cuda: Q8_0 ncols=3 MMVQ rows/block override active: %d (default 2)\n",
                                rows_override);
                    }
                    if (rows_override == 1) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 1>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    } else {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 4>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    }
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            if constexpr (type == GGML_TYPE_Q6_K) {
                const int rows_override = table_id == MMVQ_PARAMETERS_TURING && !ids && !has_fusion ? get_q6_k_ncols4_rows_override() : 0;
                if (rows_override == 1 || (rows_override == 4 && nrows_x % 4 == 0)) {
                    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
                    const dim3 block_nums((nrows_x + rows_override - 1)/rows_override,
                            nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nwarps, 1);
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true)) {
                        std::fprintf(stderr,
                                "ggml_cuda: Q6_K ncols=4 MMVQ rows/block override active: %d (table default 2)\n",
                                rows_override);
                    }
                    if (rows_override == 1) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 1>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    } else {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 4>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    }
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            if constexpr (type == GGML_TYPE_Q8_0) {
                const int rows_override = table_id == MMVQ_PARAMETERS_TURING && !ids ? get_q8_0_ncols5_rows_override() : 0;
                if (rows_override == 1 || (rows_override == 4 && nrows_x % 4 == 0)) {
                    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
                    const dim3 block_nums((nrows_x + rows_override - 1)/rows_override,
                            nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, nwarps, 1);
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true)) {
                        std::fprintf(stderr,
                                "ggml_cuda: Q8_0 ncols=5 MMVQ rows/block override active: %d (table default 2)\n",
                                rows_override);
                    }
                    if (rows_override == 1) {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 1>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    } else {
                        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, false, 4>(
                            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                            stride_row_x, stride_col_y, stride_col_dst,
                            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                            block_nums, block_dims, 0, ids_stride, stream);
                    }
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    // Zero-init would leave skip_slot=0 (a valid expert slot). Disable until set.
    fusion_local.skip_slot = -1;

    if (fusion) {
        GGML_ASSERT( !ids || (dst->ne[2] >= 1 && dst->ne[2] <= MMVQ_MAX_BATCH_SIZE));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        if (ids && dst->ne[2] > 1) {
            GGML_ASSERT(fusion->gate != nullptr && fusion->x_bias == nullptr && fusion->gate_bias == nullptr &&
                    fusion->x_scale == nullptr && fusion->gate_scale == nullptr);
        }
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.skip_slot = fusion->skip_slot;
        fusion_local.epi = fusion->epi;

        // a bias alone: the plain kernel with an add epilogue instead of the gate / bias kernel
        static const bool epi_bias = getenv("GGML_CUDA_MMVQ_EPI_BIAS") != nullptr && atoi(getenv("GGML_CUDA_MMVQ_EPI_BIAS")) != 0;
        if (epi_bias && !ids && fusion_local.x_bias != nullptr && fusion_local.gate == nullptr && fusion_local.gate_bias == nullptr &&
                fusion_local.x_scale == nullptr && fusion_local.gate_scale == nullptr && !fusion_local.epi.any() &&
                dst->ne[2] == 1 && dst->ne[3] == 1) {
            fusion_local.epi.bias = (const float *) fusion_local.x_bias;
            fusion_local.x_bias   = nullptr;
            // the bias is a planned sum: read its terms instead (the add chain did not run)
            if (ctx.graph_fusion != nullptr && !ctx.graph_fusion->bias_sum.empty()) {
                const auto it = ctx.graph_fusion->bias_sum.find(fusion->x_bias);
                if (it != ctx.graph_fusion->bias_sum.end()) {
                    fusion_local.epi.bias       = nullptr;
                    fusion_local.epi.sum_src    = it->second.first;
                    fusion_local.epi.sum_stride = it->second.second;
                }
            }
        }
    }

    // Non-fused MUL_MAT_ID carries the skip slot on the destination op_params.
    // Fused GLU destinations pass it through fusion->skip_slot above.
    if (ids && fusion_local.skip_slot < 0) {
        fusion_local.skip_slot = ggml_cuda_mul_mat_id_skip_slot(dst);
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_1_size   = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_graph_fusion * gfu = ctx.graph_fusion;
    const bool q8_1_reuse = gfu != nullptr && gfu->q8_1_active && ctx.curr_stream_no == 0 && q8_1_size <= GGML_CUDA_Q8_1_REUSE_BYTES;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = nullptr;
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        if (q8_1_reuse) {
            const int64_t key[8] = { (int64_t) (uintptr_t) src1_d, ne10, ne11, ne12, ne13, s11, s12, s13 };
            ggml_cuda_q8_1_slot * slot = gfu->q8_1_find(key);
            const bool hit = slot != nullptr;
            if (!hit) {
                slot = &gfu->q8_1_claim(key, (const char *) src1_d,
                    (const char *) src1_d + (ne13 - 1)*src1->nb[3] + (ne12 - 1)*src1->nb[2] + (ne11 - 1)*src1->nb[1] + ne10*ts_src1);
                quantize_row_q8_1_cuda(src1_d, nullptr, slot->buf, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
            }
            src1_q8_1_d = slot->buf;
            static const bool trace = getenv("GGML_CUDA_GRAPH_FUSION_TRACE") != nullptr;
            if (trace) {
                static int64_t n_hit = 0;
                static int64_t n_all = 0;
                n_hit += hit;
                if (++n_all % 2000 == 0) {
                    fprintf(stderr, "ggml_cuda: q8_1 reuse: %lld of %lld matvecs\n", (long long) n_hit, (long long) n_all);
                }
            }
        } else {
            src1_q8_1.alloc(q8_1_size);
            quantize_row_q8_1_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
            src1_q8_1_d = src1_q8_1.get();
        }
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

// dst = bias + W*x for Q6_K rows of n_super super blocks. A block of four warps does 32 rows, each warp eight of them.
// All blocks quantize the short x themselves. The 32 results are one q8_1 block.
// Same arithmetic and order of the sums as quantize_q8_1 and mul_mat_vec_q.
template <int n_super, bool do_q8_1>
__launch_bounds__(128, 1)
static __global__ void mul_mat_vec_q6_K_narrow(
        const void * GGML_CUDA_RESTRICT vw, const float * x, const float * bias, float * dst, void * q8_1) {
    constexpr int rows = QK8_1/4; // per warp
    static_assert(QI6_K == QK8_1, "a warp covers one super block");

    __shared__ block_q8_1 y[n_super*(QK_K/QK8_1)];
    __shared__ float      res[QK8_1];

    const int warp = threadIdx.y;
    const int tid  = threadIdx.x;

    const auto quantize = [&](const float xi, block_q8_1 & b, const bool with_sum) {
        const float  amax = warp_reduce_max<QK8_1>(fabsf(xi));
        const float  d    = amax / 127.0f;
        const int8_t q    = amax == 0.0f ? 0 : roundf(xi / d);
        int sum = 0;
        if (with_sum) {
            sum = warp_reduce_sum<QK8_1>((int) q);
        }
        b.qs[tid] = q;
        if (tid == 0) {
            b.ds = make_half2(d, d * sum);
        }
    };

    for (int b = warp; b < n_super*(QK_K/QK8_1); b += 4) {
        quantize(x[b*QK8_1 + tid], y[b], false);
    }
    __syncthreads();

    const int r0   = warp*rows;
    const int row0 = blockIdx.x*QK8_1 + r0;

    const float bias_i = tid < rows ? bias[row0 + tid] : 0.0f;

    float tmp[rows] = {0.0f};
#pragma unroll
    for (int k = 0; k < n_super; ++k) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            tmp[i] += vec_dot_q6_K_q8_1(vw, &y[k*(QK_K/QK8_1)], (row0 + i)*n_super + k, tid);
        }
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        const float sum = warp_reduce_sum<QK8_1>(tmp[i]);
        if (tid == i) {
            const float result = sum + bias_i;
            dst[row0 + i] = result;
            if constexpr (do_q8_1) {
                res[r0 + i] = result;
            }
        }
    }
    if constexpr (do_q8_1) {
        __syncthreads();
        if (warp == 0) {
            quantize(res[tid], ((block_q8_1 *) q8_1)[blockIdx.x], true);
        }
    }
}

bool ggml_cuda_can_mul_mat_vec_q_narrow(const ggml_tensor * mm) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    return mm->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_Q6_K && (w->ne[0] == QK_K || w->ne[0] == 2*QK_K) &&
           w->ne[1] % QK8_1 == 0 && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && mm->type == GGML_TYPE_F32 &&
           x->type == GGML_TYPE_F32 && ggml_nelements(x) == w->ne[0] && ggml_is_contiguous(x) &&
           ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == QK8_1;
}

void ggml_cuda_mul_mat_vec_q_narrow(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * bias, ggml_tensor * dst, const ggml_tensor * q8_1_tensor) {
    const ggml_tensor * w = mm->src[0];
    const float * x_d   = (const float *) mm->src[1]->data;
    const float * bias_d = (const float *) bias->data;
    float *       dst_d = (float *) dst->data;

    ggml_cuda_graph_fusion * gfu = ctx.graph_fusion;
    void * q8_1_d = nullptr;
    if (q8_1_tensor != nullptr && gfu != nullptr && gfu->q8_1_active && ctx.curr_stream_no == 0) {
        q8_1_d = gfu->q8_1_claim_fresh(q8_1_tensor);
    }
    const ggml_cuda_kernel_launch_params launch_params(dim3(w->ne[1]/QK8_1, 1, 1), dim3(QK8_1, 4, 1), 0, ctx.stream());
    const auto launch = [&](auto n_super_c, auto q8_1_c) {
        ggml_cuda_kernel_launch(mul_mat_vec_q6_K_narrow<decltype(n_super_c)::value, decltype(q8_1_c)::value>, launch_params,
                w->data, x_d, bias_d, dst_d, q8_1_d);
    };
    const auto launch_k = [&](auto q8_1_c) {
        if (w->ne[0] == QK_K) {
            launch(std::integral_constant<int, 1>{}, q8_1_c);
        } else {
            launch(std::integral_constant<int, 2>{}, q8_1_c);
        }
    };
    if (q8_1_d != nullptr) {
        launch_k(std::true_type{});
    } else {
        launch_k(std::false_type{});
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    fusion_local.skip_slot = -1;
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
