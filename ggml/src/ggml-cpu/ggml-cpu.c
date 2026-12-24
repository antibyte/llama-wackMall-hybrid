#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "iq-repack.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#include <stdatomic.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#define GGML_MOE_PROFILE_MAX_LAYERS 4096

static atomic_bool g_moe_profile_enabled;
static atomic_uint_fast64_t g_moe_profile_runs[GGML_MOE_PROFILE_MAX_LAYERS];
static atomic_uint_fast64_t g_moe_profile_wall_us[GGML_MOE_PROFILE_MAX_LAYERS];
static atomic_uint_fast64_t g_moe_profile_gate_up_us[GGML_MOE_PROFILE_MAX_LAYERS];
static atomic_uint_fast64_t g_moe_profile_activation_us[GGML_MOE_PROFILE_MAX_LAYERS];
static atomic_uint_fast64_t g_moe_profile_down_us[GGML_MOE_PROFILE_MAX_LAYERS];
static atomic_int g_moe_single_row_chunk = 64;
static atomic_bool g_moe_parallel_activation;
static atomic_bool g_moe_expert_pipeline;
static atomic_int g_moe_down_prefetch;
static atomic_bool g_moe_reuse_rows;
static atomic_bool g_moe_multi_row;
static atomic_bool g_moe_fused_gate_up;
static atomic_int g_moe_tail_skip;
static _Atomic uint64_t g_moe_tail_skipped;
static _Atomic uint64_t g_moe_tail_cold;
static _Atomic uint64_t g_fault_checked;
static _Atomic uint64_t g_fault_missing;
static _Atomic uint64_t g_fault_wait_us;
static _Atomic(ggml_cpu_moe_transient_gate_up_claim_fn) g_moe_transient_gate_up_claim;
static _Atomic(ggml_cpu_moe_transient_gate_up_fetch_fn) g_moe_transient_gate_up_fetch;
static atomic_bool g_moe_transient_gate_up_verify;
static atomic_bool g_moe_transient_gate_up_verify_seen;

// expert tiering hooks: restored after DFlash merge dropped the definitions.
// exposed via ggml_backend_cpu_get_proc_address for GGML_BACKEND_DL builds.
static const char * (*g_moe_probe_hook)(const void *, int64_t, const char *) = NULL;
static const char * (*g_moe_fetch_hook)(const void *, int64_t, const char *) = NULL;
static void (*g_moe_predict_hook)(const struct ggml_tensor *, const struct ggml_tensor *) = NULL;
static ggml_moe_file_resolver_fn g_moe_file_resolver = NULL;
static ggml_moe_use_hook_fn g_moe_use_hook = NULL;
static FILE * g_route_trace = NULL;
static int g_route_nlayers = 0;
static uint64_t g_moe_cold_us = 0;

void ggml_set_moe_probe_hook(const char * (*fn)(const void * key, int64_t expert, const char * fallback)) {
    g_moe_probe_hook = fn;
}

void ggml_set_moe_fetch_hook(const char * (*fn)(const void * key, int64_t expert, const char * fallback)) {
    g_moe_fetch_hook = fn;
}

void ggml_set_moe_file_resolver(ggml_moe_file_resolver_fn fn) {
    g_moe_file_resolver = fn;
}

ggml_moe_file_resolver_fn ggml_get_moe_file_resolver(void) {
    return g_moe_file_resolver;
}

void ggml_set_moe_use_hook(ggml_moe_use_hook_fn fn) {
    g_moe_use_hook = fn;
}

void ggml_set_moe_predict_hook(void (*fn)(const struct ggml_tensor * counts, const struct ggml_tensor * x)) {
    g_moe_predict_hook = fn;
}

void ggml_set_route_trace(FILE * f, int n_layers) {
    g_route_trace = f;
    g_route_nlayers = n_layers;
}

uint64_t ggml_moe_cold_timer_us(void) {
    return g_moe_cold_us;
}

void ggml_cpu_moe_profile_enable(bool enabled) {
    atomic_store_explicit(&g_moe_profile_enabled, enabled, memory_order_relaxed);
}

void ggml_cpu_moe_profile_reset(void) {
    for (int layer = 0; layer < GGML_MOE_PROFILE_MAX_LAYERS; ++layer) {
        atomic_store_explicit(&g_moe_profile_runs[layer], 0, memory_order_relaxed);
        atomic_store_explicit(&g_moe_profile_wall_us[layer], 0, memory_order_relaxed);
        atomic_store_explicit(&g_moe_profile_gate_up_us[layer], 0, memory_order_relaxed);
        atomic_store_explicit(&g_moe_profile_activation_us[layer], 0, memory_order_relaxed);
        atomic_store_explicit(&g_moe_profile_down_us[layer], 0, memory_order_relaxed);
    }
}

bool ggml_cpu_moe_profile_get_phases(
        int layer, uint64_t * gate_up_us, uint64_t * activation_us, uint64_t * down_us) {
    if (layer < 0 || layer >= GGML_MOE_PROFILE_MAX_LAYERS ||
            !gate_up_us || !activation_us || !down_us) {
        return false;
    }
    *gate_up_us = atomic_load_explicit(&g_moe_profile_gate_up_us[layer], memory_order_relaxed);
    *activation_us = atomic_load_explicit(&g_moe_profile_activation_us[layer], memory_order_relaxed);
    *down_us = atomic_load_explicit(&g_moe_profile_down_us[layer], memory_order_relaxed);
    return true;
}

bool ggml_cpu_moe_profile_get(int layer, uint64_t * runs, uint64_t * wall_us) {
    if (layer < 0 || layer >= GGML_MOE_PROFILE_MAX_LAYERS || !runs || !wall_us) {
        return false;
    }
    *runs = atomic_load_explicit(&g_moe_profile_runs[layer], memory_order_relaxed);
    *wall_us = atomic_load_explicit(&g_moe_profile_wall_us[layer], memory_order_relaxed);
    return *runs > 0;
}

void ggml_cpu_moe_set_single_row_chunk(int chunk_size) {
    GGML_ASSERT(chunk_size > 0);
    atomic_store_explicit(&g_moe_single_row_chunk, chunk_size, memory_order_relaxed);
}

int ggml_cpu_moe_get_single_row_chunk(void) {
    return atomic_load_explicit(&g_moe_single_row_chunk, memory_order_relaxed);
}

void ggml_cpu_moe_set_parallel_activation(bool enabled) {
    atomic_store_explicit(&g_moe_parallel_activation, enabled, memory_order_relaxed);
}

void ggml_cpu_moe_set_expert_pipeline(bool enabled) {
    atomic_store_explicit(&g_moe_expert_pipeline, enabled, memory_order_relaxed);
}

bool ggml_cpu_moe_get_expert_pipeline(void) {
    return atomic_load_explicit(&g_moe_expert_pipeline, memory_order_relaxed);
}

bool ggml_cpu_moe_get_parallel_activation(void) {
    return atomic_load_explicit(&g_moe_parallel_activation, memory_order_relaxed);
}

void ggml_cpu_moe_set_down_prefetch(int rows) {
    GGML_ASSERT(rows >= 0);
    atomic_store_explicit(&g_moe_down_prefetch, rows, memory_order_relaxed);
}

int ggml_cpu_moe_get_down_prefetch(void) {
    return atomic_load_explicit(&g_moe_down_prefetch, memory_order_relaxed);
}

void ggml_cpu_moe_set_reuse_rows(bool enabled) {
    atomic_store_explicit(&g_moe_reuse_rows, enabled, memory_order_relaxed);
}

bool ggml_cpu_moe_get_reuse_rows(void) {
    return atomic_load_explicit(&g_moe_reuse_rows, memory_order_relaxed);
}

void ggml_cpu_moe_set_multi_row(bool enabled) {
    atomic_store_explicit(&g_moe_multi_row, enabled, memory_order_relaxed);
}

bool ggml_cpu_moe_get_multi_row(void) {
    return atomic_load_explicit(&g_moe_multi_row, memory_order_relaxed);
}

void ggml_cpu_moe_set_fused_gate_up(bool enabled) {
    atomic_store_explicit(&g_moe_fused_gate_up, enabled, memory_order_relaxed);
}

bool ggml_cpu_moe_get_fused_gate_up(void) {
    return atomic_load_explicit(&g_moe_fused_gate_up, memory_order_relaxed);
}

void ggml_cpu_moe_set_tail_skip(int rank) {
    atomic_store_explicit(&g_moe_tail_skip, rank > 0 ? rank : 0, memory_order_relaxed);
}

void ggml_cpu_expert_fault_stats(uint64_t * checked, uint64_t * missing, uint64_t * wait_us) {
    *checked = atomic_load_explicit(&g_fault_checked, memory_order_relaxed);
    *missing = atomic_load_explicit(&g_fault_missing, memory_order_relaxed);
    *wait_us = atomic_load_explicit(&g_fault_wait_us, memory_order_relaxed);
}

void ggml_cpu_moe_tail_skip_stats(uint64_t * skipped, uint64_t * cold) {
    *skipped = atomic_load_explicit(&g_moe_tail_skipped, memory_order_relaxed);
    *cold    = atomic_load_explicit(&g_moe_tail_cold, memory_order_relaxed);
}

void ggml_cpu_moe_set_transient_gate_up(
        ggml_cpu_moe_transient_gate_up_claim_fn claim,
        ggml_cpu_moe_transient_gate_up_fetch_fn fetch) {
    atomic_store_explicit(&g_moe_transient_gate_up_fetch, fetch, memory_order_release);
    atomic_store_explicit(&g_moe_transient_gate_up_claim, claim, memory_order_release);
}

void ggml_cpu_moe_set_transient_gate_up_verify(bool enabled) {
    atomic_store_explicit(&g_moe_transient_gate_up_verify_seen, false, memory_order_relaxed);
    atomic_store_explicit(&g_moe_transient_gate_up_verify, enabled, memory_order_release);
}

static bool ggml_cpu_moe_profile_is_enabled(void) {
    return atomic_load_explicit(&g_moe_profile_enabled, memory_order_relaxed);
}

static void ggml_cpu_moe_profile_record(int layer, uint64_t wall_us) {
    if (layer < 0 || layer >= GGML_MOE_PROFILE_MAX_LAYERS) {
        return;
    }
    atomic_fetch_add_explicit(&g_moe_profile_runs[layer], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_moe_profile_wall_us[layer], wall_us, memory_order_relaxed);
}

static void ggml_cpu_moe_profile_record_phases(
        int layer, uint64_t gate_up_us, uint64_t activation_us, uint64_t down_us) {
    if (layer < 0 || layer >= GGML_MOE_PROFILE_MAX_LAYERS) {
        return;
    }
    atomic_fetch_add_explicit(&g_moe_profile_gate_up_us[layer], gate_up_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_moe_profile_activation_us[layer], activation_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_moe_profile_down_us[layer], down_us, memory_order_relaxed);
}

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_TURBO4_K] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo4_k_ref,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                for (int cn = 0; cn < num_rows_per_vec_dot; ++cn) {
                    memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + (cn * 16), (MIN(iir0 + blck_0, ir0_end) - iir0) * sizeof(float));
                }
            }
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

#if GGML_USE_LLAMAFILE
    if (src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t    const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                memcpy(&dst_col[iir0], tmp, (MIN(iir0 + blck_0, ir0_end) - iir0)*sizeof(float));
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

#if defined(__linux__)
// Residency of a slab is re-checked at most every 100 ms: mincore over a 1.4 MB
// slab costs ~14 us. A slab evicted in between faults as it would without this.
// GGML_CPU_EXPERT_RECHECK_MS changes the interval. Whoever evicts slabs reports them with ggml_moe_slab_evicted().
#define GGML_SLAB_CACHE_SIZE 262144

static struct {
    _Atomic uintptr_t addr;
    _Atomic int64_t   t_us;
} ggml_slab_cache[GGML_SLAB_CACHE_SIZE];

static size_t ggml_slab_cache_index(uintptr_t addr) {
    return (size_t) (((uint64_t) (addr >> 12) * 0x9E3779B97F4A7C15ull) >> 40) % GGML_SLAB_CACHE_SIZE;
}

static int64_t ggml_slab_recheck_us(void) {
    static atomic_llong value = -1;
    int64_t us = atomic_load_explicit(&value, memory_order_relaxed);
    if (us < 0) {
        const char * env = getenv("GGML_CPU_EXPERT_RECHECK_MS");
        us = env != NULL && atoi(env) > 0 ? (int64_t) atoi(env)*1000 : 100000;
        atomic_store_explicit(&value, us, memory_order_relaxed);
    }
    return us;
}

static bool ggml_slab_recently_resident(uintptr_t addr, int64_t now) {
    const size_t i = ggml_slab_cache_index(addr);
    return atomic_load_explicit(&ggml_slab_cache[i].addr, memory_order_relaxed) == addr &&
        now - atomic_load_explicit(&ggml_slab_cache[i].t_us, memory_order_relaxed) < ggml_slab_recheck_us();
}

static void ggml_slab_mark_resident(uintptr_t addr, int64_t now) {
    const size_t i = ggml_slab_cache_index(addr);
    atomic_store_explicit(&ggml_slab_cache[i].addr, addr, memory_order_relaxed);
    atomic_store_explicit(&ggml_slab_cache[i].t_us, now, memory_order_relaxed);
}
#endif

void ggml_moe_slab_evicted(const void * slab) {
#if defined(__linux__)
    const size_t i = ggml_slab_cache_index((uintptr_t) slab);
    if (atomic_load_explicit(&ggml_slab_cache[i].addr, memory_order_relaxed) == (uintptr_t) slab) {
        atomic_store_explicit(&ggml_slab_cache[i].addr, 0, memory_order_relaxed);
    }
#else
    (void) slab;
#endif
}

// Several threads fault different experts so the disk has more than one
// sequential stream. Lockstep matmul reads one expert at a time. Slabs already
// in RAM are skipped. stride is one expert; ignore tensors that are not slabs.
// Opt-in (GGML_CPU_EXPERT_READAHEAD=1): models that fit in RAM only pay for the checks.
static bool ggml_expert_readahead_enabled(void) {
#if defined(__linux__)
    static atomic_int enabled = -1;
    int value = atomic_load_explicit(&enabled, memory_order_relaxed);
    if (value < 0) {
        const char * env = getenv("GGML_CPU_EXPERT_READAHEAD");
        value = env != NULL && atoi(env) != 0;
        atomic_store_explicit(&enabled, value, memory_order_relaxed);
    }
    return value != 0;
#else
    return false;
#endif
}

// Dynamic hand-out of the missing slabs (GGML_CPU_EXPERT_FAULT_DYNAMIC=1).
//
// The static round-robin gives every thread the same number of experts, but
// not the same amount of work: a slab that is missing in the page cache costs
// a device read, a resident one does not. The barrier after the fault phase
// therefore waits for the thread that drew the slow slabs.
//
// With the dynamic path the threads first check the residency of their own
// experts and write every missing slab into a shared list. After a barrier
// they take the missing slabs from that list one by one, so the device reads
// are spread evenly over the threads and the barrier waits for the average
// instead of the slowest thread.
//
// The lists are reset by the caller (thread 0, before the barrier that
// publishes the expert selection), one list per weight tensor of the node.
#define GGML_MOE_FAULT_LISTS      3
#define GGML_MOE_FAULT_MAX_EXPERTS 1024

static struct {
    atomic_uint count;  // missing slabs written by the residency check
    atomic_uint next;   // hand-out index of the touch phase
    uint32_t   expert[GGML_MOE_FAULT_MAX_EXPERTS];
} g_fault_slab_list[GGML_MOE_FAULT_LISTS];

static void ggml_fault_slab_list_reset(int slots) {
    for (int s = 0; s < slots; ++s) {
        atomic_store_explicit(&g_fault_slab_list[s].count, 0, memory_order_relaxed);
        atomic_store_explicit(&g_fault_slab_list[s].next,  0, memory_order_relaxed);
    }
}

static bool ggml_expert_fault_dynamic(void) {
    static atomic_int enabled = -1;
    int value = atomic_load_explicit(&enabled, memory_order_relaxed);
    if (value < 0) {
        const char * env = getenv("GGML_CPU_EXPERT_FAULT_DYNAMIC");
        value = env != NULL && atoi(env) != 0;
        atomic_store_explicit(&enabled, value, memory_order_relaxed);
    }
    return value != 0;
}

// GGML_CPU_EXPERT_FAULT_MIN_TOKENS: the explicit fault phase pays off when a
// node touches many experts (the prefill). There the hints queue the reads
// deep, the device stays busy and the fault phase runs once per big batch.
// A decode node touches about eight experts; there the barrier after the fault
// phase makes every layer wait for the slowest read, while the kernel reads
// the slabs on demand and overlaps the I/O with the compute. With a threshold
// above one the explicit phase is skipped for such nodes.
static int ggml_expert_fault_min_tokens(void) {
    static atomic_int value = -1;
    int v = atomic_load_explicit(&value, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_EXPERT_FAULT_MIN_TOKENS");
        v = env != NULL ? atoi(env) : 0;
        if (v < 0) {
            v = 0;
        }
        atomic_store_explicit(&value, v, memory_order_relaxed);
    }
    return v;
}

// GGML_CPU_EXPERT_FAULT_TOUCH=0: only the residency check and the device
// hints, no touch pass. The hints queue the reads deep (measured queue depth
// 205 with them against 3.8 without them in the prefill, the device rate
// 818 against 419 MB/s), but the slabs are pulled in by the compute itself:
// the I/O overlaps the compute instead of being separated from it by the
// barrier at the end of the fault phase.
static int ggml_expert_fault_touch(void) {
    static atomic_int value = -1;
    int v = atomic_load_explicit(&value, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_EXPERT_FAULT_TOUCH");
        v = env != NULL ? atoi(env) : 1;
        atomic_store_explicit(&value, v, memory_order_relaxed);
    }
    return v != 0;
}

static void ggml_fault_expert_slabs(
        const void * base, size_t stride, const int64_t * counts, int n_expert, int ith, int nth,
        ggml_threadpool_t tp, int slot) {
#if defined(__linux__)
    if (base == NULL || counts == NULL || nth <= 0 || stride < 4096 || stride > ((size_t) 8 << 20)) {
        return;
    }
    static atomic_size_t cached_page_size = 0;
    size_t page_size = atomic_load_explicit(&cached_page_size, memory_order_relaxed);
    if (page_size == 0) {
        const long got = sysconf(_SC_PAGESIZE);
        page_size = got > 0 ? (size_t) got : 4096;
        atomic_store_explicit(&cached_page_size, page_size, memory_order_relaxed);
    }
    const size_t page = page_size;
    const int64_t now = ggml_time_us();
    // WILLNEED queues every missing slab of this thread at once; touching alone
    // faults one readahead window at a time (queue depth ~1 on NVMe). The kernel
    // reads at most one readahead window per WILLNEED call, hence the chunks.
    const uintptr_t chunk = 128 * 1024;
    uint64_t n_checked = 0;
    uint64_t n_missing = 0;
    int64_t t_touch = 0;
    // With a file descriptor the prefetch goes through posix_fadvise, which
    // reaches the device faster than madvise for the scattered expert access
    // pattern (measured on the NVMe of this machine: 3.1 GB/s against
    // 1.9 GB/s). Without one the mapping hint stays.
    int fd = -1;
    uint64_t file_offset = 0;
    if (g_moe_file_resolver) {
        g_moe_file_resolver(base, &fd, &file_offset);
    }
    // The dynamic path hands the missing slabs out over a shared index, the
    // static path keeps the round-robin over the expert indices.
    const bool dynamic = ggml_expert_fault_dynamic() && slot >= 0 && slot < GGML_MOE_FAULT_LISTS;

    // Phase 0: every thread checks the residency of its own experts and hints
    // the device for the missing ones. The hint is issued before the barrier,
    // so the device reads while the other threads still check.
    for (int e = ith; e < n_expert; e += nth) {
        if (counts[e] == 0) {
            continue;
        }
        const uintptr_t addr = (uintptr_t) base + (size_t) e * stride;
        n_checked++;
        if (ggml_slab_recently_resident(addr, now)) {
            continue;
        }
        const uintptr_t start = addr & ~(page - 1);
        const uintptr_t end = (addr + stride + page - 1) & ~(page - 1);
        unsigned char vec[2048];
        const size_t n_pages = (end - start) / page;
        if (n_pages <= sizeof(vec) && mincore((void *) start, end - start, vec) == 0) {
            size_t i = 0;
            while (i < n_pages && (vec[i] & 1)) {
                ++i;
            }
            if (i == n_pages) {
                ggml_slab_mark_resident(addr, now);
                continue;
            }
        }
        n_missing++;
        if (fd >= 0) {
            for (uintptr_t c = start; c < end; c += chunk) {
                const uint64_t len = MIN(chunk, end - c);
                posix_fadvise(fd, file_offset + (c - (uintptr_t) base), len, POSIX_FADV_WILLNEED);
            }
        } else {
            for (uintptr_t c = start; c < end; c += chunk) {
                madvise((void *) c, MIN(chunk, end - c), MADV_WILLNEED);
            }
        }
        if (dynamic) {
            const uint32_t idx = atomic_fetch_add_explicit(&g_fault_slab_list[slot].count, 1, memory_order_relaxed);
            if (idx < GGML_MOE_FAULT_MAX_EXPERTS) {
                g_fault_slab_list[slot].expert[idx] = e;
            }
        }
    }

    if (dynamic) {
        // Phase 1: the missing slabs are taken from the shared list one by one,
        // so a thread that drew a slow slab does not hold up the other threads.
        t_touch = ggml_time_us();
        if (ggml_expert_fault_touch()) {
            ggml_barrier(tp);
            const uint32_t count = atomic_load_explicit(&g_fault_slab_list[slot].count, memory_order_relaxed);
            uint32_t idx;
            while ((idx = atomic_fetch_add_explicit(&g_fault_slab_list[slot].next, 1, memory_order_relaxed)) < count) {
                const int e = (int) g_fault_slab_list[slot].expert[idx];
                const uintptr_t addr = (uintptr_t) base + (size_t) e * stride;
                if (ggml_slab_recently_resident(addr, now)) {
                    continue;
                }
                const uintptr_t start = addr & ~(page - 1);
                const uintptr_t end = (addr + stride + page - 1) & ~(page - 1);
                const volatile unsigned char * bytes = (const volatile unsigned char *) start;
                unsigned char acc = 0;
                for (size_t off = 0; off < (size_t) (end - start); off += page) {
                    acc |= bytes[off];
                }
                __asm__ __volatile__("" : "+r"(acc) :: "memory");
                ggml_slab_mark_resident(addr, now);
            }
        }
    } else if (ggml_expert_fault_touch()) {
        // Phase 1: every thread touches the missing slabs of its own experts.
        t_touch = ggml_time_us();
        for (int e = ith; e < n_expert; e += nth) {
            if (counts[e] == 0) {
                continue;
            }
            const uintptr_t addr = (uintptr_t) base + (size_t) e * stride;
            if (ggml_slab_recently_resident(addr, now)) {
                continue;
            }
            const uintptr_t start = addr & ~(page - 1);
            const uintptr_t end = (addr + stride + page - 1) & ~(page - 1);
            const volatile unsigned char * bytes = (const volatile unsigned char *) start;
            unsigned char acc = 0;
            for (size_t off = 0; off < (size_t) (end - start); off += page) {
                acc |= bytes[off];
            }
            __asm__ __volatile__("" : "+r"(acc) :: "memory");
            ggml_slab_mark_resident(addr, now);
        }
    } else {
        // No touch pass: the compute pulls the slabs in, the hints above have
        // already queued the reads.
        t_touch = ggml_time_us();
    }
    if (n_checked > 0) {
        atomic_fetch_add_explicit(&g_fault_checked, n_checked, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_fault_missing, n_missing, memory_order_relaxed);
        if (n_missing > 0) {
            atomic_fetch_add_explicit(&g_fault_wait_us, (uint64_t) (ggml_time_us() - t_touch), memory_order_relaxed);
        }
    }
#else
    (void) base; (void) stride; (void) counts; (void) n_expert; (void) ith; (void) nth;
    (void) tp; (void) slot;
#endif
}

// GGML_CPU_EXPERT_READ_SPREAD=1: small batches of a model that is larger than RAM.
// The threads check the residency of the used experts together, then hand out the reads
// of the missing ones in readahead windows instead of one thread per expert.
// The node computes the resident experts first, so their work overlaps the reads.
#define GGML_MOE_READ_MAX_WINDOWS 4096

static struct {
    atomic_int count;
    atomic_int next;
    struct {
        uint64_t offset; // in the file, or the address without a descriptor
        uint32_t len;
        int32_t  fd;
    } windows[GGML_MOE_READ_MAX_WINDOWS];
    _Atomic uint8_t missing[GGML_MOE_FAULT_MAX_EXPERTS];
} g_moe_reads;

static bool ggml_expert_read_spread(void) {
#if defined(__linux__)
    static atomic_int enabled = -1;
    int value = atomic_load_explicit(&enabled, memory_order_relaxed);
    if (value < 0) {
        const char * env = getenv("GGML_CPU_EXPERT_READ_SPREAD");
        value = env != NULL && atoi(env) != 0;
        atomic_store_explicit(&enabled, value, memory_order_relaxed);
    }
    return value != 0;
#else
    return false;
#endif
}

static void ggml_moe_reads_reset(int n_expert) {
    atomic_store_explicit(&g_moe_reads.count, 0, memory_order_relaxed);
    atomic_store_explicit(&g_moe_reads.next,  0, memory_order_relaxed);
    for (int e = 0; e < n_expert; e++) {
        atomic_store_explicit(&g_moe_reads.missing[e], 0, memory_order_relaxed);
    }
}

// queues the windows of the missing slabs of one weight; seq numbers the slabs of the node over all threads
static void ggml_moe_reads_check(const struct ggml_tensor * w, const int64_t * counts, int n_expert, int ith, int nth, int * seq) {
#if defined(__linux__)
    const size_t    page   = 4096;
    const uintptr_t window = 128*1024;
    const size_t    stride = w->nb[2];
    const int64_t   now    = ggml_time_us();
    int fd = -1;
    uint64_t file_offset = 0;
    if (g_moe_file_resolver) {
        g_moe_file_resolver(w->data, &fd, &file_offset);
    }
    uint64_t n_checked = 0;
    uint64_t n_missing = 0;
    for (int e = 0; e < n_expert; e++) {
        if (counts[e] == 0 || (*seq)++ % nth != ith) {
            continue;
        }
        n_checked++;
        const uintptr_t addr = (uintptr_t) w->data + (size_t) e*stride;
        if (ggml_slab_recently_resident(addr, now)) {
            continue;
        }
        const uintptr_t start = addr & ~(page - 1);
        const uintptr_t end   = (addr + stride + page - 1) & ~(page - 1);
        const size_t n_pages  = (end - start)/page;
        unsigned char vec[2048];
        if (n_pages > sizeof(vec) || mincore((void *) start, end - start, vec) != 0) {
            continue;
        }
        bool resident = true;
        for (uintptr_t c = start; c < end; c += window) {
            const uintptr_t len = MIN(window, end - c);
            const size_t    i0  = (c - start)/page;
            if (memchr(vec + i0, 0, len/page) == NULL) {
                continue;
            }
            resident = false;
            const int i = atomic_fetch_add_explicit(&g_moe_reads.count, 1, memory_order_relaxed);
            if (i < GGML_MOE_READ_MAX_WINDOWS) {
                g_moe_reads.windows[i].fd     = fd;
                g_moe_reads.windows[i].len    = (uint32_t) len;
                g_moe_reads.windows[i].offset = fd >= 0 ? file_offset + (c - (uintptr_t) w->data) : (uint64_t) c;
            }
        }
        if (resident) {
            ggml_slab_mark_resident(addr, now);
        } else {
            n_missing++;
            atomic_store_explicit(&g_moe_reads.missing[e], 1, memory_order_relaxed);
        }
    }
    atomic_fetch_add_explicit(&g_fault_checked, n_checked, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_fault_missing, n_missing, memory_order_relaxed);
#else
    (void) w; (void) counts; (void) n_expert; (void) ith; (void) nth; (void) seq;
#endif
}

static void ggml_moe_reads_submit(void) {
#if defined(__linux__)
    const int count = MIN(atomic_load_explicit(&g_moe_reads.count, memory_order_relaxed), GGML_MOE_READ_MAX_WINDOWS);
    int i;
    while (atomic_load_explicit(&g_moe_reads.next, memory_order_relaxed) < count &&
            (i = atomic_fetch_add_explicit(&g_moe_reads.next, 1, memory_order_relaxed)) < count) {
        if (g_moe_reads.windows[i].fd >= 0) {
            posix_fadvise(g_moe_reads.windows[i].fd, (off_t) g_moe_reads.windows[i].offset, g_moe_reads.windows[i].len, POSIX_FADV_WILLNEED);
        } else {
            madvise((void *) (uintptr_t) g_moe_reads.windows[i].offset, g_moe_reads.windows[i].len, MADV_WILLNEED);
        }
    }
#endif
}

// colibri-tier: dump routed expert ids to $LLAMA_EXPERT_TRACE
// record: magic "EXTR", il, k, n_tokens, ids[k*n_tokens] (int32)
static void expert_trace_dump(const struct ggml_tensor * src0, const struct ggml_tensor * ids) {
    if (getenv("LLAMA_EXPERT_TRACE_DEBUG")) {
        fprintf(stderr, "HOOK classic: src0='%s' ids=[%d,%d]\n", src0->name, (int) ids->ne[0], (int) ids->ne[1]);
    }

    static FILE * f = NULL;
    static bool init = false;

    if (!init) {
        const char * p = getenv("LLAMA_EXPERT_TRACE");
        f = p ? fopen(p, "wb") : NULL;
        init = true;
    }

    if (f == NULL || ids->type != GGML_TYPE_I32) {
        static bool once = false;
        if (!once && getenv("LLAMA_EXPERT_TRACE")) {
            once = true;
            fprintf(stderr, "expert_trace: classic path hit (f=%p ids_type=%d)\n", (void *) f, ids->type);
        }
        return;
    }

    int il = -1;
    if (sscanf(src0->name, "blk.%d.", &il) != 1) {
        static bool reported = false;
        if (!reported) {
            reported = true;
            fprintf(stderr, "expert_trace: skip src0='%s' type=%d\n", src0->name, src0->type);
        }
        return;
    }

    // up/gate/down share the ids tensor: record once per layer
    static const struct ggml_tensor * prev_ids = NULL;
    if (ids == prev_ids) {
        return;
    }
    prev_ids = ids;

    const int32_t hdr[4] = { 0x52545845, il, (int32_t) ids->ne[0], (int32_t)(ggml_nelements(ids)/ids->ne[0]) };

    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(ids->data, sizeof(int32_t), ggml_nelements(ids), f);
    fflush(f);
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    if (ith == 0) {
        expert_trace_dump(src0, ids);
    }

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
#endif
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));
        ggml_fault_slab_list_reset(1);

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                if (i02 < 0) {
                    float * dst_col = (float *) ((char *) dst->data + id*dst->nb[1] + iid1*dst->nb[2]);
                    memset(dst_col, 0, (size_t) dst->ne[0] * sizeof(float));
                    continue;
                }
                assert(i02 >= 0 && i02 < n_as);
                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    if (ggml_expert_readahead_enabled() && ids->ne[1] >= ggml_expert_fault_min_tokens()) {
        ggml_fault_expert_slabs(src0->data, nb02, matrix_row_counts, n_as, ith, nth, params->threadpool, 0);
        ggml_barrier(params->threadpool);
    }
    if (ith == 0 && g_moe_use_hook) {
        g_moe_use_hook(src0->data, matrix_row_counts, n_as, ids->ne[1], false);
    }

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }
}

// same as ggml_compute_forward_mul_mat_id, but computes only experts with
// cold_mask[i02] == 1; all other output slots are zeroed. cold_mask is src[3],
// an i32 tensor with n_expert entries.
static void ggml_compute_forward_mul_mat_id_cold(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    const struct ggml_tensor * mask = dst->src[3];

    const int32_t * cold_mask = (const int32_t *) mask->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    if (ith == 0) {
        expert_trace_dump(src0, ids);
    }

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
    }

    if (ith == 0) {
        // hot slots are not computed below, so the whole dst is zeroed first
        memset(dst->data, 0, ggml_nbytes(dst));

        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));
        ggml_fault_slab_list_reset(1);

        // group rows by src0 matrix, skipping hot experts
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                assert(i02 >= 0 && i02 < n_as);

                if (cold_mask[i02] == 0) {
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    if (ggml_expert_readahead_enabled() && ids->ne[1] >= ggml_expert_fault_min_tokens()) {
        ggml_fault_expert_slabs(src0->data, nb02, matrix_row_counts, n_as, ith, nth, params->threadpool, 0);
        ggml_barrier(params->threadpool);
    }
    if (ith == 0 && g_moe_use_hook) {
        g_moe_use_hook(src0->data, matrix_row_counts, n_as, ids->ne[1], false);
    }

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }
}

// fused cold-expert MoE: computes down(silu(gate(x)) * up(x)) only for slots
// whose expert is cold (cold_mask[e] == 1); hot slots are zeroed.
// src = {gate, up, down, x, ids, cold_mask, counts(optional)}
static void ggml_compute_forward_moe_count(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }

    const struct ggml_tensor * ids    = dst->src[0];
    struct ggml_tensor       * counts = dst->src[1];

    int32_t * cnt = (int32_t *) counts->data;
    const int n_as = counts->ne[0] - 1;

    for (int64_t t = 0; t < ids->ne[1]; t++) {
        for (int id = 0; id < ids->ne[0]; id++) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
            if (e >= 0 && e < n_as) {
                cnt[e]++;
                cnt[n_as]++;
            }
        }
    }

    ((float *) dst->data)[0] = 0.0f;
}

static void ggml_moe_activate_range(
        float * gate, const float * up, int64_t begin, int64_t end, bool is_gelu) {
    if (is_gelu) {
        for (int64_t i = begin; i < end; i++) {
            const float g = gate[i];
            const float gelu_g = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g)));
            gate[i] = gelu_g * up[i];
        }
    } else {
        for (int64_t i = begin; i < end; i++) {
            const float g = gate[i];
            const float silu_g = g / (1.0f + expf(-g));
            gate[i] = silu_g * up[i];
        }
    }
}

// out = relu(limit*tanh(x/limit))^2, or relu(x)^2 without a limit
static void ggml_moe_relu_sqr_range(float * x, int64_t begin, int64_t end, float limit) {
    int64_t i = begin;
    const float inv = limit > 0.0f ? 1.0f/limit : 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 zero = _mm256_setzero_ps();
    if (limit > 0.0f) {
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256 vlim = _mm256_set1_ps(limit);
        const __m256 one  = _mm256_set1_ps(1.0f);
        const __m256 two  = _mm256_set1_ps(2.0f);
        const __m256 tiny = _mm256_set1_ps(0.1f);
        for (; i + 8 <= end; i += 8) {
            const __m256 y = _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), zero);
            if (_mm256_testz_ps(_mm256_cmp_ps(y, zero, _CMP_GT_OQ), _mm256_cmp_ps(y, zero, _CMP_GT_OQ))) {
                _mm256_storeu_ps(x + i, zero);
                continue;
            }
            // tanh(y) = 1 - 2/(exp(2y) + 1), and y - y^3/3 + 2*y^5/15 where that form loses digits
            const __m256 e  = ggml_v_expf(_mm256_mul_ps(two, y));
            const __m256 t1 = _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(e, one)));
            const __m256 y2 = _mm256_mul_ps(y, y);
            const __m256 c  = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(2.0f/15.0f), y2, _mm256_set1_ps(-1.0f/3.0f)), y2, one);
            const __m256 t2 = _mm256_mul_ps(y, c);
            const __m256 r  = _mm256_mul_ps(vlim, _mm256_blendv_ps(t1, t2, _mm256_cmp_ps(y, tiny, _CMP_LT_OQ)));
            _mm256_storeu_ps(x + i, _mm256_mul_ps(r, r));
        }
    } else {
        for (; i + 8 <= end; i += 8) {
            const __m256 r = _mm256_max_ps(_mm256_loadu_ps(x + i), zero);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(r, r));
        }
    }
#endif
    for (; i < end; i++) {
        float r = x[i] > 0.0f ? x[i] : 0.0f;
        if (limit > 0.0f) {
            r = limit*tanhf(r*inv);
        }
        x[i] = r*r;
    }
}

// act: enum ggml_moe_cold_act with DEFAULT resolved; scale (1.0f: none) multiplies gate and up first;
// limit > 0 (SiLU only): up clamped to [-limit, limit], silu(gate) to at most limit
static void ggml_moe_activate_range_act(
        float * gate, float * up, int64_t begin, int64_t end, int act, float beta, float lb, float scale, float limit) {
    if (act == GGML_MOE_COLD_ACT_RELU_SQR) {
        ggml_moe_relu_sqr_range(gate, begin, end, beta);
        return;
    }
    if (scale != 1.0f) {
        for (int64_t i = begin; i < end; i++) {
            gate[i] *= scale;
            up[i]   *= scale;
        }
    }
    if (act == GGML_MOE_COLD_ACT_SILU && limit > 0.0f) {
        for (int64_t i = begin; i < end; i++) {
            const float g = gate[i];
            const float silu_g = fminf(g / (1.0f + expf(-g)), limit);
            const float u = fminf(fmaxf(up[i], -limit), limit);
            gate[i] = silu_g * u;
        }
        return;
    }
    if (act == GGML_MOE_COLD_ACT_SITU) {
        const float inv_beta = 1.0f/beta;
        const float inv_lb   = lb > 0.0f ? 1.0f/lb : 0.0f;
        for (int64_t i = begin; i < end; i++) {
            const float g = gate[i];
            const float u = lb > 0.0f ? lb*tanhf(up[i]*inv_lb) : up[i];
            gate[i] = beta*tanhf(g*inv_beta)/(1.0f + expf(-g))*u;
        }
        return;
    }
    ggml_moe_activate_range(gate, up, begin, end, act == GGML_MOE_COLD_ACT_GELU);
}

// expert of a global cold column: col0 is ascending, empty experts share the next one's start
static int ggml_moe_column_expert(const int64_t * col0, const int64_t * counts, int n_as, int64_t c) {
    int lo = 0, hi = n_as - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1)/2;
        if (col0[mid] <= c) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    while (lo > 0 && counts[lo] == 0) {
        lo--;
    }
    return lo;
}

// types whose AVX2 vec_dot takes several columns of the second operand at once
static bool ggml_cpu_moe_multi_row_type(enum ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS;
}

// larger batches keep the activation on all threads
#define GGML_MOE_PIPELINE_MAX_TOKENS 8

static void ggml_compute_forward_moe_cold(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * w_gate = dst->src[0];
    const struct ggml_tensor * w_up   = dst->src[1];
    const struct ggml_tensor * w_down = dst->src[2];
    const struct ggml_tensor * x      = dst->src[3];
    const struct ggml_tensor * ids    = dst->src[4];
    const struct ggml_tensor * mask   = dst->src[5];
    const struct ggml_tensor * counts = dst->src[6];

    const int32_t * cold_mask = (const int32_t *) mask->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // optional pre-gate predict + route trace (tier module may set these)
    if (ith == 0) {
        if (g_moe_predict_hook && counts) {
            g_moe_predict_hook(counts, x);
        }
        // probe/fetch hooks are for weight-address override paths (warm prefetch / pread).
        // the current fused cold kernel uses resident weight tensors; keep hooks linked.
        (void) g_moe_probe_hook;
        (void) g_moe_fetch_hook;
        if (g_route_trace && ids) {
            const int layer = g_route_nlayers > 0 ? (int) (g_moe_cold_us % (uint64_t) g_route_nlayers) : -1;
            for (int64_t t = 0; t < ids->ne[1]; t++) {
                fprintf(g_route_trace, "%llu,%d", (unsigned long long) t, layer);
                for (int id = 0; id < ids->ne[0]; id++) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
                    fprintf(g_route_trace, ",%d", e);
                }
                fprintf(g_route_trace, "\n");
            }
        }
    }

    // gate and up may differ in type (mixed-quant layouts keep some up tensors at Q6_K or Q8_0 next to a
    // Q4_K gate); when they dot against different quantizations of x, x is quantized once for each.
    // down may use any quant
    const enum ggml_type type_g = w_gate->type;
    const enum ggml_type type_u = w_up->type;
    const enum ggml_type type_d = w_down->type;
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[1] == 1 && x->nb[0] == sizeof(float));

    const int64_t ne_embd  = x->ne[0];
    const int64_t n_ff     = w_down->ne[0];
    // experts without a gate: gate_out holds the only product, up_out stays unused
    const bool    no_gate  = w_gate == w_up && n_ff == w_gate->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t n_out    = w_down->ne[1];
    const int n_ids = ids->ne[0];
    const int n_as  = w_gate->ne[2];
    GGML_ASSERT(n_as > 0);

    ggml_vec_dot_t    const vec_dot_g = type_traits_cpu[type_g].vec_dot;
    ggml_vec_dot_t    const vec_dot_u = type_traits_cpu[type_u].vec_dot;
    enum ggml_type    const vdt_g     = type_traits_cpu[type_g].vec_dot_type;
    ggml_from_float_t const from_fx   = type_traits_cpu[vdt_g].from_float;
    enum ggml_type    const vdt_u     = type_traits_cpu[type_u].vec_dot_type;
    ggml_from_float_t const from_fu   = type_traits_cpu[vdt_u].from_float;
    const bool              split_xq  = vdt_u != vdt_g;
    ggml_vec_dot_t    const vec_dot_d = type_traits_cpu[type_d].vec_dot;
    enum ggml_type    const vdt_d     = type_traits_cpu[type_d].vec_dot_type;
    ggml_from_float_t const from_fa   = type_traits_cpu[vdt_d].from_float;

    const size_t q_embd   = ggml_row_size(vdt_g, ne_embd);
    const size_t q_embd_u = ggml_row_size(vdt_u, ne_embd);
    const size_t q_ff   = ggml_row_size(vdt_d, n_ff);

    void * wdata_cur = params->wdata;

    char * xq = (char *) incr_ptr_aligned(&wdata_cur, n_tokens*q_embd, sizeof(int64_t));
    char * xq_u = split_xq ? (char *) incr_ptr_aligned(&wdata_cur, n_tokens*q_embd_u, sizeof(int64_t)) : xq;

    int64_t * matrix_row_counts =
        (int64_t *) incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows =
        (struct mmid_row_mapping *) incr_ptr_aligned(&wdata_cur, n_as*(int64_t)n_ids*n_tokens*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    int64_t * col0 =
        (int64_t *) incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] =
        (char (*)[CACHE_LINE_SIZE]) incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE*n_as, CACHE_LINE_SIZE);

    // intermediates for the cold slots, indexed by global cold column
    const int64_t maxc = (int64_t) n_ids*n_tokens;
    float * gate_out = (float *) incr_ptr_aligned(&wdata_cur, 2*n_ff*maxc*sizeof(float), CACHE_LINE_SIZE);
    float * up_out   = gate_out + n_ff*maxc;
    char  * act_q    = (char *)  incr_ptr_aligned(&wdata_cur, q_ff*maxc, CACHE_LINE_SIZE);

    uint8_t * transient_gate_up =
        (uint8_t *) incr_ptr_aligned(&wdata_cur, (size_t) maxc*sizeof(uint8_t), sizeof(int64_t));
    int64_t * transient_count =
        (int64_t *) incr_ptr_aligned(&wdata_cur, sizeof(int64_t), sizeof(int64_t));
    float * transient_verify =
        (float *) incr_ptr_aligned(&wdata_cur, 2*n_ff*sizeof(float), CACHE_LINE_SIZE);

    // Shared only while optional profiling is active. Keeping it in the
    // graph work buffer avoids process-global timing state between barriers.
    int64_t * phase_clock =
        (int64_t *) incr_ptr_aligned(&wdata_cur, 4*sizeof(int64_t), sizeof(int64_t));

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    const bool profile_phases = ggml_cpu_moe_profile_is_enabled();
    const int profile_layer = profile_phases ? dst->op_params[0] : -1;
    const bool multi_row = ggml_cpu_moe_get_multi_row() && ggml_cpu_has_avx2();
    const bool reuse_rows = ggml_cpu_moe_get_reuse_rows() || multi_row;
    const bool multi_gate_up = multi_row && ggml_cpu_moe_multi_row_type(type_g) && ggml_cpu_moe_multi_row_type(type_u);
    const bool multi_down = multi_row && ggml_cpu_moe_multi_row_type(type_d);
    const bool fused_gate_up = ggml_cpu_moe_get_fused_gate_up() && !no_gate &&
            type_g == GGML_TYPE_Q4_K && type_u == GGML_TYPE_Q4_K && ggml_cpu_has_avx2();
    const bool verify_transient = atomic_load_explicit(&g_moe_transient_gate_up_verify, memory_order_acquire);
    const bool read_spread = ggml_expert_readahead_enabled() && ggml_expert_read_spread() &&
            n_tokens <= GGML_MOE_PIPELINE_MAX_TOKENS && n_as <= GGML_MOE_FAULT_MAX_EXPERTS;

    // quantize x once (twice for mixed gate/up dot types), shared by all experts
    for (int64_t t = ith; t < n_tokens; t += nth) {
        from_fx((const float *) ((const char *) x->data + t*x->nb[2]), xq + t*q_embd, ne_embd);
        if (split_xq) {
            from_fu((const float *) ((const char *) x->data + t*x->nb[2]), xq_u + t*q_embd_u, ne_embd);
        }
    }

    // the columns of the experts that are computed elsewhere are zero
    for (int64_t i = ith; i < n_ids*n_tokens; i += nth) {
        const int64_t t  = i/n_ids;
        const int64_t id = i%n_ids;
        const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
        if (e >= 0 && e < n_as && cold_mask[e] == 0) {
            memset((char *) dst->data + t*dst->nb[2] + id*dst->nb[1], 0, n_out*sizeof(float));
        }
    }

    if (ith == 0) {
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));
        ggml_fault_slab_list_reset(GGML_MOE_FAULT_LISTS);
        if (read_spread) {
            ggml_moe_reads_reset(n_as);
        }

        int32_t * cnt = counts ? (int32_t *) counts->data : NULL;

        // tail skip: the best rank of each expert over the batch. ids are in
        // router order (argsort top-k), so the slot index is the rank.
        const int tail_rank = atomic_load_explicit(&g_moe_tail_skip, memory_order_relaxed);
        const bool tail_on = tail_rank > 0 && tail_rank < n_ids && n_ids <= 255 && n_as <= 1024;
        uint8_t tail_min[1024];
        if (tail_on) {
            memset(tail_min, 0xff, (size_t) n_as);
            for (int64_t t = 0; t < n_tokens; t++) {
                for (int id = 0; id < n_ids; id++) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
                    if (e >= 0 && e < n_as && id < tail_min[e]) {
                        tail_min[e] = (uint8_t) id;
                    }
                }
            }
        }
        uint64_t n_cold = 0;
        uint64_t n_skipped = 0;

        for (int64_t t = 0; t < n_tokens; t++) {
            for (int id = 0; id < n_ids; id++) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + t*ids->nb[1] + id*ids->nb[0]);
                GGML_ASSERT(e >= 0 && e < n_as);
                if (cnt) {
                    cnt[e]++;
                    cnt[n_as]++;
                }
                const bool cold = cold_mask[e] != 0;
                n_cold += cold;
                if (!cold || (tail_on && tail_min[e] >= tail_rank)) {
                    // Phase C overwrites each computed (token, slot) column exactly once.
                    if (cold) {
                        memset((char *) dst->data + t*dst->nb[2] + id*dst->nb[1], 0, n_out*sizeof(float));
                    }
                    n_skipped += cold;
                    continue;
                }
                matrix_rows[e*(int64_t)n_ids*n_tokens + matrix_row_counts[e]] = (struct mmid_row_mapping) {id, (int32_t) t};
                matrix_row_counts[e]++;
            }
        }
        if (tail_on) {
            atomic_fetch_add_explicit(&g_moe_tail_skipped, n_skipped, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_moe_tail_cold, n_cold, memory_order_relaxed);
        }

        int64_t coff = 0;
        for (int e = 0; e < n_as; e++) {
            col0[e] = coff;
            coff += matrix_row_counts[e];
            if (matrix_row_counts[e] > 0) {
                atomic_int * ctr = (atomic_int *) atomic_current_chunk[e];
                atomic_store_explicit(ctr + 0, nth, memory_order_relaxed);
                atomic_store_explicit(ctr + 1, nth, memory_order_relaxed);
                atomic_store_explicit(ctr + 2, 0, memory_order_relaxed);
            }
        }
        memset(transient_gate_up, 0, (size_t) maxc*sizeof(uint8_t));
        *transient_count = 0;
        ggml_cpu_moe_transient_gate_up_claim_fn claim =
            atomic_load_explicit(&g_moe_transient_gate_up_claim, memory_order_acquire);
        if (claim) {
            const int layer = dst->op_params[0];
            for (int e = 0; e < n_as; ++e) {
                for (int64_t c = 0; c < matrix_row_counts[e]; ++c) {
                    const struct mmid_row_mapping rm = matrix_rows[e*(int64_t)n_ids*n_tokens + c];
                    if (claim(layer, e, rm.i2, n_ff)) {
                        transient_gate_up[col0[e] + c] = 1;
                        (*transient_count)++;
                    }
                }
            }
        }
    }

    ggml_barrier(params->threadpool);
    if (read_spread) {
        int seq = 0;
        ggml_moe_reads_check(w_gate, matrix_row_counts, n_as, ith, nth, &seq);
        if (w_up != w_gate) {
            ggml_moe_reads_check(w_up, matrix_row_counts, n_as, ith, nth, &seq);
        }
        ggml_moe_reads_check(w_down, matrix_row_counts, n_as, ith, nth, &seq);
        ggml_barrier(params->threadpool);
        ggml_moe_reads_submit();
    } else if (ggml_expert_readahead_enabled() && n_tokens >= ggml_expert_fault_min_tokens()) {
        ggml_fault_expert_slabs(w_gate->data, w_gate->nb[2], matrix_row_counts, n_as, ith, nth, params->threadpool, 0);
        if (w_up != w_gate) {
            ggml_fault_expert_slabs(w_up->data, w_up->nb[2], matrix_row_counts, n_as, ith, nth, params->threadpool, 1);
        }
        ggml_fault_expert_slabs(w_down->data, w_down->nb[2], matrix_row_counts, n_as, ith, nth, params->threadpool, 2);
        ggml_barrier(params->threadpool);
    }
    if (profile_phases) {
        if (ith == 0) {
            phase_clock[0] = ggml_time_us();
        }
        ggml_barrier(params->threadpool);
    }

    int act = dst->op_params[1];
    if (act == GGML_MOE_COLD_ACT_DEFAULT) {
        act = (w_gate == w_up) ? GGML_MOE_COLD_ACT_GELU : GGML_MOE_COLD_ACT_SILU;
    }
    float act_beta, act_lb, act_limit;
    memcpy(&act_beta,  &dst->op_params[2], sizeof(float));
    memcpy(&act_lb,    &dst->op_params[3], sizeof(float));
    memcpy(&act_limit, &dst->op_params[4], sizeof(float));
    // src[7] is either the i64 gate weight pointers (unused here) or the f32 gate/up scale
    const float * gu_scale = (dst->src[7] && dst->src[7]->type == GGML_TYPE_F32) ? (const float *) dst->src[7]->data : NULL;

    // expert pipeline: no barriers between the phases, each expert moves on by itself
    // the thread that finishes the last gate/up rows of an expert computes its activation, then its down rows may start
    // counters in the cache line of an expert: chunk, threads left, activation done
    const bool pipeline = nth > 1 && ggml_cpu_moe_get_expert_pipeline() && n_tokens <= GGML_MOE_PIPELINE_MAX_TOKENS &&
            *transient_count == 0 && !verify_transient && !profile_phases;

    if (ith == 0 && g_moe_use_hook) {
        g_moe_use_hook(w_gate->data, matrix_row_counts, n_as, n_tokens, true);
    }

    // the experts whose weights are still on their way from the disk come last
    const int n_pass = pipeline && read_spread && atomic_load_explicit(&g_moe_reads.count, memory_order_relaxed) > 0 ? 2 : 1;
    for (int pass = 0; pass < n_pass; pass++) {
        // phase A: gate/up dots for all cold slots into gate_out/up_out
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            const int64_t cne1 = matrix_row_counts[cur_a];
            if (cne1 == 0 || (n_pass > 1 && atomic_load_explicit(&g_moe_reads.missing[cur_a], memory_order_relaxed) != pass)) {
                continue;
            }
            const char * wg = (const char *) w_gate->data + cur_a*w_gate->nb[2];
            const char * wu = no_gate ? wg : (w_gate == w_up) ? (wg + n_ff*w_gate->nb[1]) : ((const char *) w_up->data + cur_a*w_up->nb[2]);

            const int64_t nr0 = n_ff;
            const int64_t nr1 = cne1;

            int chunk_size = 16;
            // A shared expert in a two-token verify batch also fits in one column tile.
            if (nr1 == 1 || (n_tokens == 2 && nr1 == 2)) {
                chunk_size = ggml_cpu_moe_get_single_row_chunk();
            }
            const bool disable_chunking = ggml_is_numa();
            int64_t nchunk0 = (nr0 + chunk_size - 1)/chunk_size;
            int64_t nchunk1 = (nr1 + chunk_size - 1)/chunk_size;
            if (nchunk0*nchunk1 < nth*4 || disable_chunking) {
                nchunk0 = nr0 > nr1 ? nth : 1;
                nchunk1 = nr0 > nr1 ? 1 : nth;
            }
            const int64_t dr0 = (nr0 + nchunk0 - 1)/nchunk0;
            const int64_t dr1 = (nr1 + nchunk1 - 1)/nchunk1;

            int current_chunk = ith;
            atomic_int * ctr = (atomic_int *)(atomic_current_chunk + cur_a);

            while (current_chunk < nchunk0*nchunk1) {
                const int64_t ith0 = current_chunk % nchunk0;
                const int64_t ith1 = current_chunk / nchunk0;
                const int64_t ir0_start = dr0*ith0, ir0_end = MIN(ir0_start + dr0, nr0);
                const int64_t ir1_start = dr1*ith1, ir1_end = MIN(ir1_start + dr1, nr1);

                if (reuse_rows && ir1_end - ir1_start > 1) {
                    for (int64_t i = ir0_start; i < ir0_end; i++) {
                        __builtin_prefetch(wg + (i + 1)*w_gate->nb[1], 0, 3);
                        __builtin_prefetch(wu + (i + 1)*w_up->nb[1], 0, 3);
                        for (int64_t c = ir1_start; c < ir1_end;) {
                            if (transient_gate_up[col0[cur_a] + c] && !verify_transient) {
                                c++;
                                continue;
                            }
                            const struct mmid_row_mapping rm = matrix_rows[cur_a*(int64_t)n_ids*n_tokens + c];
                            const char * xcol = xq + (int64_t) rm.i2*q_embd;
                            const char * xcol_u = xq_u + (int64_t) rm.i2*q_embd_u;
                            int run = 1;
                            if (multi_gate_up) {
                                while (run < 4 && c + run < ir1_end) {
                                    if (transient_gate_up[col0[cur_a] + c + run] && !verify_transient) {
                                        break;
                                    }
                                    const struct mmid_row_mapping next =
                                        matrix_rows[cur_a*(int64_t)n_ids*n_tokens + c + run];
                                    if (next.i2 != rm.i2 + run) {
                                        break;
                                    }
                                    run++;
                                }
                            }
                            if (run > 1) {
                                float gres[4];
                                float ures[4];
                                vec_dot_g(ne_embd, gres, sizeof(float),
                                        wg + i*w_gate->nb[1], 0, xcol, q_embd, run);
                                if (!no_gate) {
                                    vec_dot_u(ne_embd, ures, sizeof(float),
                                            wu + i*w_up->nb[1], 0, xcol_u, q_embd_u, run);
                                }
                                for (int r = 0; r < run; ++r) {
                                    gate_out[(col0[cur_a] + c + r)*n_ff + i] = gres[r];
                                    if (!no_gate) {
                                        up_out[(col0[cur_a] + c + r)*n_ff + i] = ures[r];
                                    }
                                }
                            } else {
                                float * gout = gate_out + (col0[cur_a] + c)*n_ff;
                                float * uout = up_out   + (col0[cur_a] + c)*n_ff;
                                if (fused_gate_up) {
                                    ggml_vec_dot_q4_K_q8_K_pair(ne_embd, &gout[i], &uout[i],
                                            wg + i*w_gate->nb[1], wu + i*w_up->nb[1], xcol);
                                } else {
                                    vec_dot_g(ne_embd, &gout[i], 0, wg + i*w_gate->nb[1], 0, xcol, 0, 1);
                                    if (!no_gate) {
                                        vec_dot_u(ne_embd, &uout[i], 0, wu + i*w_up->nb[1], 0, xcol_u, 0, 1);
                                    }
                                }
                            }
                            c += run;
                        }
                    }
                } else {
                    for (int64_t c = ir1_start; c < ir1_end; c++) {
                        if (transient_gate_up[col0[cur_a] + c] && !verify_transient) {
                            continue;
                        }
                        const struct mmid_row_mapping rm = matrix_rows[cur_a*(int64_t)n_ids*n_tokens + c];
                        const char * xcol = xq + (int64_t) rm.i2*q_embd;
                        const char * xcol_u = xq_u + (int64_t) rm.i2*q_embd_u;
                        float * gout = gate_out + (col0[cur_a] + c)*n_ff;
                        float * uout = up_out   + (col0[cur_a] + c)*n_ff;
                        for (int64_t i = ir0_start; i < ir0_end; i++) {
                            __builtin_prefetch(wg + (i + 1)*w_gate->nb[1], 0, 3);
                            __builtin_prefetch(wu + (i + 1)*w_up->nb[1], 0, 3);
                            if (fused_gate_up) {
                                ggml_vec_dot_q4_K_q8_K_pair(ne_embd, &gout[i], &uout[i],
                                        wg + i*w_gate->nb[1], wu + i*w_up->nb[1], xcol);
                            } else {
                                vec_dot_g(ne_embd, &gout[i], 0, wg + i*w_gate->nb[1], 0, xcol, 0, 1);
                                if (!no_gate) {
                                    vec_dot_u(ne_embd, &uout[i], 0, wu + i*w_up->nb[1], 0, xcol_u, 0, 1);
                                }
                            }
                        }
                    }
                }

                if (nth >= nchunk0*nchunk1) {
                    break;
                }
                current_chunk = atomic_fetch_add_explicit(ctr, 1, memory_order_relaxed);
            }
            if (pipeline && atomic_fetch_sub_explicit(ctr + 1, 1, memory_order_acq_rel) == 1) {
                const float sc = gu_scale ? gu_scale[cur_a] : 1.0f;
                for (int64_t c = col0[cur_a]; c < col0[cur_a] + cne1; c++) {
                    ggml_moe_activate_range_act(gate_out + c*n_ff, up_out + c*n_ff, 0, n_ff, act, act_beta, act_lb, sc, act_limit);
                    from_fa(gate_out + c*n_ff, act_q + c*q_ff, n_ff);
                }
                atomic_store_explicit(ctr + 0, nth, memory_order_relaxed);
                atomic_store_explicit(ctr + 2, 1, memory_order_release);
            }
        }

        if (!pipeline) {
            if (verify_transient) {
                ggml_barrier(params->threadpool);
            }
            if (*transient_count > 0 && ith == 0) {
                ggml_cpu_moe_transient_gate_up_fetch_fn fetch =
                    atomic_load_explicit(&g_moe_transient_gate_up_fetch, memory_order_acquire);
                GGML_ASSERT(fetch);
                const int layer = dst->op_params[0];
                for (int e = 0; e < n_as; ++e) {
                    for (int64_t c = 0; c < matrix_row_counts[e]; ++c) {
                        if (transient_gate_up[col0[e] + c]) {
                            const struct mmid_row_mapping rm = matrix_rows[e*(int64_t)n_ids*n_tokens + c];
                            float * gate = gate_out + (col0[e] + c)*n_ff;
                            float * up = up_out + (col0[e] + c)*n_ff;
                            float * fetch_gate = verify_transient ? transient_verify : gate;
                            float * fetch_up = verify_transient ? transient_verify + n_ff : up;
                            GGML_ASSERT(fetch(layer, e, rm.i2, fetch_gate, fetch_up, n_ff));
                            if (verify_transient) {
                                const size_t bytes = (size_t) n_ff*sizeof(float);
                                if (memcmp(gate, fetch_gate, bytes) != 0 || memcmp(up, fetch_up, bytes) != 0) {
                                    int64_t first = -1;
                                    bool first_is_up = false;
                                    for (int64_t i = 0; i < n_ff; ++i) {
                                        if (memcmp(gate + i, fetch_gate + i, sizeof(float)) != 0) {
                                            first = i;
                                            break;
                                        }
                                        if (memcmp(up + i, fetch_up + i, sizeof(float)) != 0) {
                                            first = i;
                                            first_is_up = true;
                                            break;
                                        }
                                    }
                                    const float cpu = first_is_up ? up[first] : gate[first];
                                    const float gpu = first_is_up ? fetch_up[first] : fetch_gate[first];
                                    uint32_t cpu_bits;
                                    uint32_t gpu_bits;
                                    memcpy(&cpu_bits, &cpu, sizeof(cpu_bits));
                                    memcpy(&gpu_bits, &gpu, sizeof(gpu_bits));
                                    fprintf(stderr, "ggml_cpu_moe: transient mismatch layer=%d expert=%d token=%d part=%s index=%lld cpu=%08x gpu=%08x\n",
                                            layer, e, rm.i2, first_is_up ? "up" : "gate", (long long) first, cpu_bits, gpu_bits);
                                } else if (!atomic_exchange_explicit(&g_moe_transient_gate_up_verify_seen, true, memory_order_relaxed)) {
                                    fprintf(stderr, "ggml_cpu_moe: transient verification active; first row is bit-exact\n");
                                }
                            }
                        }
                    }
                }
            }
            ggml_barrier(params->threadpool);
            if (profile_phases) {
                if (ith == 0) {
                    phase_clock[1] = ggml_time_us();
                }
                ggml_barrier(params->threadpool);
            }

            // phase B (multi-threaded): activation (SwiGLU/GELU/SITU) + quantize the intermediate
            const int64_t total_cols = n_as > 0 ? (col0[n_as - 1] + matrix_row_counts[n_as - 1]) : 0;
            if (ggml_cpu_moe_get_parallel_activation()) {
                // A decode graph often has fewer cold columns than CPU workers. Split
                // the activation at quant-block boundaries so all workers can help a
                // singleton column without changing any quantization block's inputs.
                const int64_t block = ggml_blck_size(vdt_d);
                GGML_ASSERT(block > 0 && n_ff % block == 0);
                const int64_t blocks_per_col = n_ff / block;
                const int64_t total_blocks = total_cols * blocks_per_col;
                int64_t current = total_blocks * ith / nth;
                const int64_t end = total_blocks * (ith + 1) / nth;

                while (current < end) {
                    const int64_t c = current / blocks_per_col;
                    const int64_t column_end = MIN(end, (c + 1)*blocks_per_col);
                    const int64_t i0 = (current % blocks_per_col)*block;
                    const int64_t i1 = i0 + (column_end - current)*block;
                    float * go = gate_out + c*n_ff;
                    float * uo = up_out + c*n_ff;
                    const float sc = gu_scale ? gu_scale[ggml_moe_column_expert(col0, matrix_row_counts, n_as, c)] : 1.0f;
                    ggml_moe_activate_range_act(go, uo, i0, i1, act, act_beta, act_lb, sc, act_limit);
                    from_fa(go + i0, act_q + c*q_ff + ggml_row_size(vdt_d, i0), i1 - i0);
                    current = column_end;
                }
            } else {
                for (int64_t c = ith; c < total_cols; c += nth) {
                    float * go = gate_out + c*n_ff;
                    float * uo = up_out + c*n_ff;
                    const float sc = gu_scale ? gu_scale[ggml_moe_column_expert(col0, matrix_row_counts, n_as, c)] : 1.0f;
                    ggml_moe_activate_range_act(go, uo, 0, n_ff, act, act_beta, act_lb, sc, act_limit);
                    from_fa(go, act_q + c*q_ff, n_ff);
                }
            }

            if (ith == 0) {
                // reset phase-C chunk counters
                for (int e = 0; e < n_as; e++) {
                    if (matrix_row_counts[e] > 0) {
                        atomic_store_explicit((atomic_int *) atomic_current_chunk[e], nth, memory_order_relaxed);
                    }
                }
            }

            ggml_barrier(params->threadpool);
            if (profile_phases) {
                if (ith == 0) {
                    phase_clock[2] = ggml_time_us();
                }
                ggml_barrier(params->threadpool);
            }
        }

        // phase C: down dots for all cold slots, scattered into dst
        const int down_prefetch = ggml_cpu_moe_get_down_prefetch();
        for (int cur_a = 0; cur_a < n_as; ++cur_a) {
            const int64_t cne1 = matrix_row_counts[cur_a];
            if (cne1 == 0 || (n_pass > 1 && atomic_load_explicit(&g_moe_reads.missing[cur_a], memory_order_relaxed) != pass)) {
                continue;
            }
            const char * wd = (const char *) w_down->data + cur_a*w_down->nb[2];
            if (pipeline) {
                atomic_int * activated = (atomic_int *) atomic_current_chunk[cur_a] + 2;
                while (!atomic_load_explicit(activated, memory_order_acquire)) {
                    ggml_thread_cpu_relax();
                }
            }

            const int64_t nr0 = n_out;
            const int64_t nr1 = cne1;

            int chunk_size = 16;
            if (nr1 == 1 || (n_tokens == 2 && nr1 == 2)) {
                chunk_size = ggml_cpu_moe_get_single_row_chunk();
            }
            const bool disable_chunking = ggml_is_numa();
            int64_t nchunk0 = (nr0 + chunk_size - 1)/chunk_size;
            int64_t nchunk1 = (nr1 + chunk_size - 1)/chunk_size;
            if (nchunk0*nchunk1 < nth*4 || disable_chunking) {
                nchunk0 = nr0 > nr1 ? nth : 1;
                nchunk1 = nr0 > nr1 ? 1 : nth;
            }
            if (pipeline && nchunk1 == 1) {
                // the threads arrive at different times: smaller parts even that out
                nchunk0 = MAX(nchunk0, MIN(4*nth, (nr0 + 15)/16));
            }
            const int64_t dr0 = (nr0 + nchunk0 - 1)/nchunk0;
            const int64_t dr1 = (nr1 + nchunk1 - 1)/nchunk1;

            int current_chunk = ith;
            atomic_int * ctr = (atomic_int *)(atomic_current_chunk + cur_a);

            while (current_chunk < nchunk0*nchunk1) {
                const int64_t ith0 = current_chunk % nchunk0;
                const int64_t ith1 = current_chunk / nchunk0;
                const int64_t ir0_start = dr0*ith0, ir0_end = MIN(ir0_start + dr0, nr0);
                const int64_t ir1_start = dr1*ith1, ir1_end = MIN(ir1_start + dr1, nr1);

                if (reuse_rows && ir1_end - ir1_start > 1) {
                    for (int64_t j = ir0_start; j < ir0_end; j++) {
                        if (down_prefetch > 0 && j + down_prefetch < ir0_end) {
                            __builtin_prefetch(wd + (j + down_prefetch)*w_down->nb[1], 0, 3);
                        }
                        for (int64_t c = ir1_start; c < ir1_end;) {
                            const int run = multi_down ? MIN(4, ir1_end - c) : 1;
                            const char * acol = act_q + (col0[cur_a] + c)*q_ff;
                            float results[4];
                            vec_dot_d(n_ff, results, sizeof(float),
                                    wd + j*w_down->nb[1], 0, acol, run > 1 ? q_ff : 0, run);
                            for (int r = 0; r < run; ++r) {
                                const struct mmid_row_mapping rm =
                                    matrix_rows[cur_a*(int64_t)n_ids*n_tokens + c + r];
                                float * dst_col = (float *) ((char *) dst->data +
                                        rm.i1*dst->nb[1] + (int64_t) rm.i2*dst->nb[2]);
                                dst_col[j] = results[r];
                            }
                            c += run;
                        }
                    }
                } else {
                    for (int64_t c = ir1_start; c < ir1_end; c++) {
                        const struct mmid_row_mapping rm = matrix_rows[cur_a*(int64_t)n_ids*n_tokens + c];
                        const char * acol = act_q + (col0[cur_a] + c)*q_ff;
                        float * dst_col = (float *) ((char *) dst->data + rm.i1*dst->nb[1] + (int64_t) rm.i2*dst->nb[2]);
                        if (down_prefetch > 0) {
                            for (int64_t j = ir0_start; j < ir0_end; j++) {
                                if (j + down_prefetch < ir0_end) {
                                    __builtin_prefetch(wd + (j + down_prefetch)*w_down->nb[1], 0, 3);
                                }
                                vec_dot_d(n_ff, &dst_col[j], 0, wd + j*w_down->nb[1], 0, acol, 0, 1);
                            }
                        } else {
                            for (int64_t j = ir0_start; j < ir0_end; j++) {
                                vec_dot_d(n_ff, &dst_col[j], 0, wd + j*w_down->nb[1], 0, acol, 0, 1);
                            }
                        }
                    }
                }

                if (nth >= nchunk0*nchunk1) {
                    break;
                }
                current_chunk = atomic_fetch_add_explicit(ctr, 1, memory_order_relaxed);
            }
        }
    }

    if (profile_phases) {
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            phase_clock[3] = ggml_time_us();
            ggml_cpu_moe_profile_record_phases(
                    profile_layer,
                    (uint64_t) (phase_clock[1] - phase_clock[0]),
                    (uint64_t) (phase_clock[2] - phase_clock[1]),
                    (uint64_t) (phase_clock[3] - phase_clock[2]));
        }
    }
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ADD1:
            {
                ggml_compute_forward_add1(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID_COLD:
            {
                ggml_compute_forward_mul_mat_id_cold(params, tensor);
            } break;
        case GGML_OP_MOE_COLD:
            {
                ggml_compute_forward_moe_cold(params, tensor);
            } break;
        case GGML_OP_MOE_COUNT:
            {
                ggml_compute_forward_moe_count(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_INF:
            {
                ggml_compute_forward_diag_mask_inf(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
            {
                ggml_compute_forward_diag_mask_zero(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_MHC_ROUTE:
            {
                ggml_compute_forward_mhc_route(params, tensor);
            } break;
        case GGML_OP_MHC_MERGE:
            {
                ggml_compute_forward_mhc_merge(params, tensor);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                ggml_compute_forward_top_k_mask(params, tensor);
            } break;
        case GGML_OP_ROUND_NVFP4:
            {
                ggml_compute_forward_round_nvfp4(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_MEAN:
            {
                ggml_compute_forward_get_rows_mean(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_TURBO4_WHT:
            {
                GGML_ABORT("GGML_OP_TURBO4_WHT requires the CUDA backend");
            }
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

// GGML_CPU_GET_ROWS_MT_MIB=N (default 0 = off): get_rows from a source of at least N MiB runs on all threads.
// A lookup table larger than the page cache keeps (Qwen4's 10.7 GiB hashed PLE table: every token reads its
// own random rows) misses pages; a single thread faults them in one 4 KiB read at a time (Qwen4 prefill:
// ~16k faults, ~2 s per 2048-token ubatch). Threads fault their rows in parallel.
static size_t ggml_cpu_get_rows_mt_bytes(void) {
    static atomic_llong value = -1;
    long long v = atomic_load_explicit(&value, memory_order_relaxed);
    if (v < 0) {
        const char * env = getenv("GGML_CPU_GET_ROWS_MT_MIB");
        v = env != NULL ? atoll(env) : 0;
        v = v > 0 ? v << 20 : 0;
        atomic_store_explicit(&value, v, memory_order_relaxed);
    }
    return (size_t) v;
}

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT_ID_COLD:
        case GGML_OP_MOE_COLD:
        case GGML_OP_OUT_PROD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
        case GGML_OP_SET_ROWS:
            {
                // FIXME: get_rows can use additional threads, but the cost of launching additional threads
                // decreases performance with GPU offloading
                //n_tasks = n_threads;
                n_tasks = 1;
                if (node->op == GGML_OP_GET_ROWS && ggml_cpu_get_rows_mt_bytes() > 0 &&
                        ggml_nbytes(node->src[0]) >= ggml_cpu_get_rows_mt_bytes()) {
                    n_tasks = n_threads;
                }
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_MHC_ROUTE:
        case GGML_OP_MHC_MERGE:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_GET_ROWS_MEAN:
        case GGML_OP_ROUND_NVFP4:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MOE_COUNT:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__gnu_linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                case GGML_OP_ADD1:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;

                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                    } break;
                case GGML_OP_MUL_MAT_ID:
                case GGML_OP_MUL_MAT_ID_COLD:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                    } break;
                case GGML_OP_MOE_COLD:
                    {
                        cur = 0;
                        const struct ggml_tensor * w_gate = node->src[0];
                        const struct ggml_tensor * w_up   = node->src[1];
                        const struct ggml_tensor * w_down = node->src[2];
                        const struct ggml_tensor * x      = node->src[3];
                        const struct ggml_tensor * ids    = node->src[4];
                        const enum ggml_type vdt_g = type_traits_cpu[w_gate->type].vec_dot_type;
                        const enum ggml_type vdt_u = type_traits_cpu[w_up->type].vec_dot_type;
                        const enum ggml_type vdt_d = type_traits_cpu[w_down->type].vec_dot_type;
                        const int n_as = w_gate->ne[2];
                        const int64_t maxc = ids->ne[0]*ids->ne[1];
                        // quantized x (a second copy when gate and up dot against different types)
                        cur += ggml_row_size(vdt_g, ggml_nelements(x)) + sizeof(int64_t);
                        if (vdt_u != vdt_g) {
                            cur += ggml_row_size(vdt_u, ggml_nelements(x)) + sizeof(int64_t);
                        }
                        // matrix_row_counts + col0
                        cur += 2*n_as*sizeof(int64_t) + 2*sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*maxc*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic chunk counters
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // gate_out + up_out
                        cur += 2*w_gate->ne[1]*maxc*sizeof(float) + CACHE_LINE_SIZE;
                        // act_q
                        cur += ggml_row_size(vdt_d, w_gate->ne[1])*maxc + CACHE_LINE_SIZE;
                        // transient Gate+Up ownership flags
                        cur += maxc*sizeof(uint8_t) + 2*sizeof(int64_t);
                        // transient Gate+Up verification scratch
                        cur += 2*w_gate->ne[1]*sizeof(float) + CACHE_LINE_SIZE;
                        // optional phase timing scratch
                        cur += 4*sizeof(int64_t) + sizeof(int64_t);
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if (node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v = node->src[2]->ne[0];
                        const int64_t K   = ggml_get_op_params_i32(node, 0);
                        const int64_t S_k = node->src[0]->ne[0];
                        const int64_t per_thread = MAX(S_k, S_v) + (K > 1 ? S_k * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

// GGML_CPU_SITU_FUSION=1 (default 0): the SITU expert activation of build_moe_ffn (Inkling 2),
//   beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb) over the gate and up halves of the merged gate_up output,
// in one pass instead of cont, cont, four scales, two tanh, sigmoid and two muls: one thread barrier instead of
// eleven per expert block. The same float operations in the same order, so the result is bit-identical.
static bool ggml_cpu_situ_fusion_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * env = getenv("GGML_CPU_SITU_FUSION");
        enabled = env != NULL && atoi(env) != 0;
    }
    return enabled != 0;
}

static bool ggml_cpu_situ_scale_ok(const struct ggml_tensor * t, const struct ggml_tensor * src) {
    float b;
    memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    return t->op == GGML_OP_SCALE && t->src[0] == src && b == 0.0f;
}

static bool ggml_cpu_situ_unary_ok(const struct ggml_tensor * t, const struct ggml_tensor * src, enum ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op && t->src[0] == src;
}

// returns the number of graph nodes after node_n that the fused pass covers, 0 if the pattern does not match
static int ggml_cpu_try_fuse_situ(const struct ggml_cgraph * cgraph, const int node_n, const struct ggml_compute_params * params) {
    struct ggml_tensor * n[11];
    int idx[11];
    int k = 0;
    for (int i = node_n; i < cgraph->n_nodes && k < 11; i++) {
        struct ggml_tensor * t = cgraph->nodes[i];
        if (ggml_op_is_empty(t->op)) {
            continue; // the row views of gate_up
        }
        n[k] = t;
        idx[k] = i;
        k++;
    }
    if (k < 11) {
        return 0;
    }
    // gate: cont, scale(1/beta), tanh, scale(beta), sigmoid(cont), mul; up: cont, scale(1/lb), tanh, scale(lb); mul
    if (n[0]->op != GGML_OP_CONT || n[6]->op != GGML_OP_CONT ||
            !ggml_cpu_situ_scale_ok(n[1], n[0]) || !ggml_cpu_situ_unary_ok(n[2], n[1], GGML_UNARY_OP_TANH) ||
            !ggml_cpu_situ_scale_ok(n[3], n[2]) || !ggml_cpu_situ_unary_ok(n[4], n[0], GGML_UNARY_OP_SIGMOID) ||
            n[5]->op != GGML_OP_MUL || n[5]->src[0] != n[3] || n[5]->src[1] != n[4] ||
            !ggml_cpu_situ_scale_ok(n[7], n[6]) || !ggml_cpu_situ_unary_ok(n[8], n[7], GGML_UNARY_OP_TANH) ||
            !ggml_cpu_situ_scale_ok(n[9], n[8]) ||
            n[10]->op != GGML_OP_MUL || n[10]->src[0] != n[5] || n[10]->src[1] != n[9]) {
        return 0;
    }
    for (int j = 0; j < 11; j++) {
        if (n[j]->type != GGML_TYPE_F32 || !ggml_are_same_shape(n[j], n[0]) || !ggml_is_contiguous(n[j])) {
            return 0;
        }
        // the intermediate results are never written: nothing outside the chain may read them
        if (j < 10 && ((n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx[j]) != (j == 0 ? 2 : 1))) {
            return 0;
        }
    }
    const struct ggml_tensor * g = n[0]->src[0];
    const struct ggml_tensor * u = n[6]->src[0];
    if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || !ggml_are_same_shape(g, n[0]) || !ggml_are_same_shape(u, n[0]) ||
            g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float)) {
        return 0;
    }
    float s1, s2, s3, s4;
    memcpy(&s1, n[1]->op_params, sizeof(float));
    memcpy(&s2, n[3]->op_params, sizeof(float));
    memcpy(&s3, n[7]->op_params, sizeof(float));
    memcpy(&s4, n[9]->op_params, sizeof(float));

    struct ggml_tensor * dst = n[10];
    const int64_t nc = dst->ne[0];
    const int64_t ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t total = ggml_nelements(dst);
    // contiguous element ranges per thread (8 decode rows would leave half of 16 threads idle)
    const int64_t per = (total + params->nth - 1) / params->nth;
    const int64_t e0 = per * params->ith;
    const int64_t e1 = MIN(e0 + per, total);
    float * out = (float *) dst->data;
    for (int64_t e = e0; e < e1; ) {
        const int64_t r = e / nc, i0 = e % nc;
        const int64_t i1 = r % ne1, i2 = (r / ne1) % ne2, i3 = r / (ne1*ne2);
        const float * gr = (const float *) ((const char *) g->data + i1*g->nb[1] + i2*g->nb[2] + i3*g->nb[3]);
        const float * ur = (const float *) ((const char *) u->data + i1*u->nb[1] + i2*u->nb[2] + i3*u->nb[3]);
        const int64_t iend = MIN(nc, i0 + (e1 - e));
        for (int64_t i = i0; i < iend; i++) {
            const float x   = gr[i];
            const float a   = tanhf(x*s1)*s2;
            const float sg  = 1.f / (1.f + expf(-x));
            const float act = a*sg;
            const float b   = tanhf(ur[i]*s3)*s4;
            out[r*nc + i] = act*b;
        }
        e += iend - i0;
    }
    return idx[10] - node_n;
}

// GGML_CPU_MOE_PIPELINE=1 (default 0): one-token MoE with the SITU activation (Inkling 2): gate_up mul_mat_id, the
// SITU chain and the down mul_mat_id as one pipelined pass. Even threads compute the gate_up rows expert slot by slot;
// odd threads activate and quantize a finished slot and compute its down rows meanwhile, so the compute-bound IQ
// gate_up dots and the memory-bound down dots run at the same time (on SMT siblings as the OS places them; pinning
// thread i to CPU i measured no better). Odd threads help with gate_up rows while no slot is ready for them. Every row
// uses the same vec_dot and from_float calls as mul_mat_id and the SITU float operations of ggml_cpu_try_fuse_situ:
// the output is bit-identical. Inkling decode at 4.8k context: CPU experts 33.1 -> 30.7 ms per token.
// GGML_CPU_MOE_PIPELINE_ROWS: rows per work item (default 32).
static bool ggml_cpu_moe_pipeline_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * env = getenv("GGML_CPU_MOE_PIPELINE");
        enabled = env != NULL && atoi(env) != 0;
    }
    return enabled != 0;
}

static int ggml_cpu_moe_pipeline_rows(void) {
    static int rows = -1;
    if (rows < 0) {
        const char * env = getenv("GGML_CPU_MOE_PIPELINE_ROWS");
        rows = env != NULL ? MAX(1, atoi(env)) : 32;
    }
    return rows;
}

// GGML_CPU_MOE_IQ_REPACK=1 (default 0, needs GGML_CPU_MOE_PIPELINE): the gate_up rows of IQ1_S, IQ2_* and IQ3_* experts are
// kept a second time in a wider form that needs no grid lookups (iq-repack.h). The original stays for the device copies.
// An expert is queued when the CPU computes it for the first time, a helper thread converts it (new memory can wait for the
// kernel), and the stock dot products serve it until then. Both give the same bits, so the moment of the switch does not
// show in the output. GGML_CPU_MOE_IQ_REPACK_MIB: at most this much memory (default 8192).
// The copy belongs to the address of the weights: ggml_cpu_moe_iq_repack_free() before they are freed or changed.
#define GGML_MOE_IQ_REPACK_MAX   256
#define GGML_MOE_IQ_REPACK_QUEUE 4096

struct ggml_moe_iq_repack {
    const char *         data;     // weights, NULL: unused entry
    enum ggml_type       type;
    int64_t              n, nr;    // columns, rows per expert
    size_t               row_size; // of the repacked form
    char *               rows;
    atomic_uchar *       state;    // per expert: 0 not used yet, 1 queued, 2 ready, 3 over the budget
    ggml_iq_repack_dot_t dot;
};

struct ggml_moe_iq_repack_job {
    struct ggml_moe_iq_repack * e;
    int32_t                     expert;
};

static struct ggml_moe_iq_repack     g_moe_iq_repack[GGML_MOE_IQ_REPACK_MAX];
static int                           g_moe_iq_repack_n  = 0;
static atomic_int                    g_moe_iq_repack_on = -1;
static size_t                        g_moe_iq_repack_left = 0; // bytes of the budget
// under the critical section: a ring of jobs, the helper lives as long as there are any
static struct ggml_moe_iq_repack_job g_moe_iq_repack_queue[GGML_MOE_IQ_REPACK_QUEUE];
static int                           g_moe_iq_repack_head = 0, g_moe_iq_repack_jobs = 0;
static bool                          g_moe_iq_repack_helper = false;
static struct ggml_moe_iq_repack *   g_moe_iq_repack_busy   = NULL; // entry the helper works on

void ggml_cpu_moe_set_iq_repack(bool enabled) {
    atomic_store_explicit(&g_moe_iq_repack_on, enabled, memory_order_relaxed);
}

static thread_ret_t ggml_cpu_moe_iq_repack_helper(void * arg) {
    UNUSED(arg);
    ggml_critical_section_start();
    while (g_moe_iq_repack_jobs > 0) {
        const struct ggml_moe_iq_repack_job job = g_moe_iq_repack_queue[g_moe_iq_repack_head];
        g_moe_iq_repack_head = (g_moe_iq_repack_head + 1) % GGML_MOE_IQ_REPACK_QUEUE;
        g_moe_iq_repack_jobs--;
        if (job.e == NULL) {
            continue; // its weights are gone
        }
        g_moe_iq_repack_busy = job.e;
        ggml_critical_section_end();
        const struct ggml_moe_iq_repack * e = job.e;
        const size_t src_row = ggml_row_size(e->type, e->n);
        const char * src = e->data + (size_t) (job.expert*e->nr)*src_row;
        char       * dst = e->rows + (size_t) (job.expert*e->nr)*e->row_size;
        for (int64_t r = 0; r < e->nr; r++) {
            ggml_iq_repack_row(e->type, src + (size_t) r*src_row, dst + (size_t) r*e->row_size, e->n);
        }
        atomic_store_explicit(&e->state[job.expert], 2, memory_order_release);
        ggml_critical_section_start();
        g_moe_iq_repack_busy = NULL;
    }
    g_moe_iq_repack_helper = false;
    ggml_critical_section_end();
    return 0;
}

// the repacked rows of an expert, NULL: not ready, the first caller queues it
static const char * ggml_cpu_moe_iq_repack_rows(struct ggml_moe_iq_repack * e, int32_t expert) {
    unsigned char state = atomic_load_explicit(&e->state[expert], memory_order_acquire);
    if (state == 0 && atomic_compare_exchange_strong(&e->state[expert], &state, 1)) {
        const size_t size = (size_t) e->nr*e->row_size;
        bool start = false;
        ggml_critical_section_start();
        if (g_moe_iq_repack_jobs < GGML_MOE_IQ_REPACK_QUEUE && g_moe_iq_repack_left >= size) {
            g_moe_iq_repack_left -= size;
            const int tail = (g_moe_iq_repack_head + g_moe_iq_repack_jobs) % GGML_MOE_IQ_REPACK_QUEUE;
            g_moe_iq_repack_queue[tail] = (struct ggml_moe_iq_repack_job) { e, expert };
            g_moe_iq_repack_jobs++;
            start = !g_moe_iq_repack_helper;
            g_moe_iq_repack_helper = true;
        } else {
            // a full queue is asked again
            atomic_store_explicit(&e->state[expert], g_moe_iq_repack_left >= size ? 0 : 3, memory_order_relaxed);
        }
        ggml_critical_section_end();
        if (start) {
            ggml_thread_t thread;
            if (ggml_thread_create(&thread, NULL, ggml_cpu_moe_iq_repack_helper, NULL) == 0) {
#if defined(_WIN32)
                CloseHandle(thread);
#else
                pthread_detach(thread);
#endif
            } else {
                ggml_cpu_moe_iq_repack_helper(NULL);
            }
        }
    }
    return state == 2 ? e->rows + (size_t) (expert*e->nr)*e->row_size : NULL;
}

// waits until the helper has no work left (tests)
void ggml_cpu_moe_iq_repack_wait(void) {
    for (;;) {
        ggml_critical_section_start();
        const bool idle = !g_moe_iq_repack_helper;
        ggml_critical_section_end();
        if (idle) {
            return;
        }
        sched_yield();
    }
}

void ggml_cpu_moe_iq_repack_free(const struct ggml_tensor * w) {
    ggml_critical_section_start();
    for (int i = 0; i < g_moe_iq_repack_n; i++) {
        struct ggml_moe_iq_repack * e = &g_moe_iq_repack[i];
        if (e->data == NULL || e->data != w->data) {
            continue;
        }
        for (int k = 0; k < g_moe_iq_repack_jobs; k++) {
            struct ggml_moe_iq_repack_job * job = &g_moe_iq_repack_queue[(g_moe_iq_repack_head + k) % GGML_MOE_IQ_REPACK_QUEUE];
            job->e = job->e == e ? NULL : job->e;
        }
        while (g_moe_iq_repack_busy == e) {
            ggml_critical_section_end();
            sched_yield();
            ggml_critical_section_start();
        }
        for (int64_t x = 0; x < w->ne[2]; x++) {
            const int state = atomic_load(&e->state[x]);
            g_moe_iq_repack_left += state == 1 || state == 2 ? (size_t) e->nr*e->row_size : 0;
        }
        free(e->rows);
        free(e->state);
        e->data = NULL;
    }
    ggml_critical_section_end();
}

// the entry of the expert weights w, NULL: off, no such form or no memory
static struct ggml_moe_iq_repack * ggml_cpu_moe_iq_repack_get(const struct ggml_tensor * w) {
    int on = atomic_load_explicit(&g_moe_iq_repack_on, memory_order_relaxed);
    if (on < 0) {
        const char * env = getenv("GGML_CPU_MOE_IQ_REPACK");
        on = env != NULL && atoi(env) != 0;
        atomic_store_explicit(&g_moe_iq_repack_on, on, memory_order_relaxed);
    }
    const size_t row_size = on ? ggml_iq_repack_row_size(w->type, w->ne[0]) : 0;
    if (row_size == 0 || w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->nb[2] != (size_t) w->ne[1]*w->nb[1]) {
        return NULL;
    }
    struct ggml_moe_iq_repack * res   = NULL;
    struct ggml_moe_iq_repack * empty = NULL;
    ggml_critical_section_start();
    static bool budget_read = false;
    if (!budget_read) {
        budget_read = true;
        const char * env = getenv("GGML_CPU_MOE_IQ_REPACK_MIB");
        g_moe_iq_repack_left += (size_t) (env != NULL ? MAX(atoi(env), 0) : 8192) << 20;
    }
    for (int i = 0; i < g_moe_iq_repack_n && res == NULL; i++) {
        struct ggml_moe_iq_repack * e = &g_moe_iq_repack[i];
        if (e->data == w->data) {
            res = e;
        } else if (e->data == NULL) {
            empty = e;
        }
    }
    if (res == NULL && empty == NULL && g_moe_iq_repack_n < GGML_MOE_IQ_REPACK_MAX) {
        empty = &g_moe_iq_repack[g_moe_iq_repack_n];
    }
    if (res == NULL && empty != NULL) {
        // the pages get memory when their experts are converted
        struct ggml_moe_iq_repack e = { w->data, w->type, w->ne[0], w->ne[1], row_size, NULL, NULL, ggml_iq_repack_dot(w->type) };
        const size_t size = GGML_PAD(row_size*(size_t) (w->ne[1]*w->ne[2]), 2u << 20);
#if defined(_WIN32)
        e.rows = malloc(size);
#else
        void * p = NULL;
        e.rows = posix_memalign(&p, 2u << 20, size) == 0 ? p : NULL;
#endif
        e.state = calloc((size_t) w->ne[2], sizeof(atomic_uchar));
        if (e.rows != NULL && e.state != NULL) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
            madvise(e.rows, size, MADV_HUGEPAGE);
#endif
            res  = empty;
            *res = e;
            g_moe_iq_repack_n = MAX(g_moe_iq_repack_n, (int) (res - g_moe_iq_repack) + 1);
        } else {
            free(e.rows);
            free(e.state);
        }
    }
    ggml_critical_section_end();
    return res;
}

#define GGML_MOE_PIPE_MAX_SLOTS 16
#define GGML_MOE_PIPE_ACT_CHUNK 128

struct ggml_moe_pipe_ctr {
    atomic_int v;
    char pad[CACHE_LINE_SIZE - sizeof(atomic_int)];
};

// gate_up rows [r0, r1) of an expert
static void ggml_cpu_moe_pipe_gate_up(const struct ggml_tensor * w, struct ggml_moe_iq_repack * rp, int32_t expert,
        int64_t r0, int64_t r1, const void * x, float * out) {
    const int n = (int) w->ne[0];
    const char * wide = rp != NULL ? ggml_cpu_moe_iq_repack_rows(rp, expert) : NULL;
    if (wide != NULL) {
        for (int64_t r = r0; r < r1; r++) {
            rp->dot(n, &out[r], wide + (size_t) r*rp->row_size, x);
        }
        return;
    }
    const char * src = (const char *) w->data + expert*w->nb[2];
    ggml_vec_dot_t const dot = type_traits_cpu[w->type].vec_dot;
    for (int64_t r = r0; r < r1; r++) {
        dot(n, &out[r], 0, src + r*w->nb[1], 0, x, 0, 1);
    }
}

static int ggml_cpu_try_fuse_moe_pipeline(const struct ggml_cgraph * cgraph, const int node_n, const struct ggml_compute_params * params) {
    struct ggml_tensor * mm_gu = cgraph->nodes[node_n];
    // the compute nodes behind it: the 11 SITU nodes, then the down mul_mat_id
    struct ggml_tensor * n[12];
    int idx[12];
    int k = 0;
    for (int i = node_n + 1; i < cgraph->n_nodes && k < 12; i++) {
        struct ggml_tensor * t = cgraph->nodes[i];
        if (ggml_op_is_empty(t->op)) {
            continue;
        }
        n[k] = t;
        idx[k] = i;
        k++;
    }
    if (k < 12) {
        return 0;
    }
    struct ggml_tensor * mm_dn = n[11];
    const struct ggml_tensor * w_gu = mm_gu->src[0];
    const struct ggml_tensor * x    = mm_gu->src[1];
    const struct ggml_tensor * ids  = mm_gu->src[2];
    const struct ggml_tensor * w_dn = mm_dn->op == GGML_OP_MUL_MAT_ID ? mm_dn->src[0] : NULL;
    if (w_dn == NULL || mm_dn->src[1] != n[10] || mm_dn->src[2] != ids || ids->ne[1] != 1 || ids->type != GGML_TYPE_I32 ||
            x->type != GGML_TYPE_F32 || ggml_nrows(x) != 1 || !ggml_is_contiguous(x) ||
            mm_gu->type != GGML_TYPE_F32 || mm_dn->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm_gu) || !ggml_is_contiguous(mm_dn) ||
            ids->ne[0] > GGML_MOE_PIPE_MAX_SLOTS || params->nth < 2) {
        return 0;
    }
    // the SITU chain on the two row views of the gate_up output
    const int n_ff = (int) n[0]->ne[0];
    const int n_slots = (int) ids->ne[0];
    if (n[0]->op != GGML_OP_CONT || n[6]->op != GGML_OP_CONT ||
            !ggml_cpu_situ_scale_ok(n[1], n[0]) || !ggml_cpu_situ_unary_ok(n[2], n[1], GGML_UNARY_OP_TANH) ||
            !ggml_cpu_situ_scale_ok(n[3], n[2]) || !ggml_cpu_situ_unary_ok(n[4], n[0], GGML_UNARY_OP_SIGMOID) ||
            n[5]->op != GGML_OP_MUL || n[5]->src[0] != n[3] || n[5]->src[1] != n[4] ||
            !ggml_cpu_situ_scale_ok(n[7], n[6]) || !ggml_cpu_situ_unary_ok(n[8], n[7], GGML_UNARY_OP_TANH) ||
            !ggml_cpu_situ_scale_ok(n[9], n[8]) ||
            n[10]->op != GGML_OP_MUL || n[10]->src[0] != n[5] || n[10]->src[1] != n[9]) {
        return 0;
    }
    const struct ggml_tensor * gv = n[0]->src[0];
    const struct ggml_tensor * uv = n[6]->src[0];
    if (gv->view_src != mm_gu || uv->view_src != mm_gu || gv->nb[0] != sizeof(float) || uv->nb[0] != sizeof(float) ||
            gv->ne[1] != n_slots || uv->ne[1] != n_slots || uv->ne[0] != n_ff || n[10]->ne[1] != n_slots ||
            ggml_nelements(n[10]) != (int64_t) n_ff*n_slots || w_dn->ne[0] != n_ff || n_ff % GGML_MOE_PIPE_ACT_CHUNK != 0) {
        return 0;
    }
    for (int j = 0; j < 11; j++) {
        if (n[j]->type != GGML_TYPE_F32 || (n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(cgraph, idx[j]) != (j == 0 ? 2 : 1)) {
            return 0;
        }
    }
    if ((mm_gu->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, node_n) != 2) {
        return 0;
    }
    const enum ggml_type t_gu = w_gu->type, t_dn = w_dn->type;
    const enum ggml_type vt_gu = type_traits_cpu[t_gu].vec_dot_type, vt_dn = type_traits_cpu[t_dn].vec_dot_type;
    ggml_vec_dot_t const dot_dn = type_traits_cpu[t_dn].vec_dot;
    if (type_traits_cpu[t_gu].vec_dot == NULL || dot_dn == NULL || type_traits_cpu[vt_gu].from_float == NULL || type_traits_cpu[vt_dn].from_float == NULL ||
            w_gu->nb[0] != ggml_type_size(t_gu) || w_dn->nb[0] != ggml_type_size(t_dn) ||
            GGML_MOE_PIPE_ACT_CHUNK % ggml_blck_size(vt_dn) != 0 || x->ne[0] % ggml_blck_size(vt_gu) != 0 ||
            type_traits_cpu[t_gu].nrows != 1 || type_traits_cpu[t_dn].nrows != 1) {
        return 0;
    }
    // work memory: the quantized input, the quantized activations, the counters
    const size_t xq_size = ggml_row_size(vt_gu, x->ne[0]);
    const size_t hq_row  = ggml_row_size(vt_dn, n_ff);
    void * wcur = params->wdata;
    char * xq = incr_ptr_aligned(&wcur, xq_size, CACHE_LINE_SIZE);
    char * hq = incr_ptr_aligned(&wcur, hq_row*n_slots, CACHE_LINE_SIZE);
    struct ggml_moe_pipe_ctr * ctr = incr_ptr_aligned(&wcur, sizeof(struct ggml_moe_pipe_ctr)*5*GGML_MOE_PIPE_MAX_SLOTS, CACHE_LINE_SIZE);
    struct ggml_moe_iq_repack ** rp_shared = incr_ptr_aligned(&wcur, CACHE_LINE_SIZE, CACHE_LINE_SIZE);
    if (params->wsize < (size_t) ((char *) wcur - (char *) params->wdata)) {
        return 0;
    }
    struct ggml_moe_pipe_ctr * gu_next  = ctr;
    struct ggml_moe_pipe_ctr * gu_done  = ctr + 1*GGML_MOE_PIPE_MAX_SLOTS;
    struct ggml_moe_pipe_ctr * act_next = ctr + 2*GGML_MOE_PIPE_MAX_SLOTS;
    struct ggml_moe_pipe_ctr * act_done = ctr + 3*GGML_MOE_PIPE_MAX_SLOTS;
    struct ggml_moe_pipe_ctr * dn_next  = ctr + 4*GGML_MOE_PIPE_MAX_SLOTS;

    const int ith = params->ith, nth = params->nth;
    const int rows = ggml_cpu_moe_pipeline_rows();
    const int64_t nr_gu = w_gu->ne[1], nr_dn = w_dn->ne[1];
    const int nch_gu  = (int) ((nr_gu + rows - 1)/rows);
    const int nch_dn  = (int) ((nr_dn + rows - 1)/rows);
    const int nch_act = n_ff / GGML_MOE_PIPE_ACT_CHUNK;

    if (ith == 0) {
        type_traits_cpu[vt_gu].from_float((const float *) x->data, xq, x->ne[0]);
        for (int s = 0; s < 5*GGML_MOE_PIPE_MAX_SLOTS; s++) {
            atomic_store_explicit(&ctr[s].v, 0, memory_order_relaxed);
        }
        *rp_shared = ggml_cpu_moe_iq_repack_get(w_gu);
    }
    ggml_barrier(params->threadpool);
    struct ggml_moe_iq_repack * rp = *rp_shared;

    float s1, s2, s3, s4;
    memcpy(&s1, n[1]->op_params, sizeof(float));
    memcpy(&s2, n[3]->op_params, sizeof(float));
    memcpy(&s3, n[7]->op_params, sizeof(float));
    memcpy(&s4, n[9]->op_params, sizeof(float));

    int32_t eid[GGML_MOE_PIPE_MAX_SLOTS];
    for (int s = 0; s < n_slots; s++) {
        eid[s] = *(const int32_t *) ((const char *) ids->data + s*ids->nb[0]);
    }

    // even threads: gate_up rows, slot by slot
    if (ith % 2 == 0) {
        for (int s = 0; s < n_slots; s++) {
            if (eid[s] < 0) {
                continue;
            }
            float * out = (float *) ((char *) mm_gu->data + s*mm_gu->nb[1]);
            int c;
            while ((c = atomic_fetch_add_explicit(&gu_next[s].v, 1, memory_order_relaxed)) < nch_gu) {
                const int64_t r0 = (int64_t) c*rows, r1 = MIN(r0 + rows, nr_gu);
                ggml_cpu_moe_pipe_gate_up(w_gu, rp, eid[s], r0, r1, xq, out);
                atomic_fetch_add_explicit(&gu_done[s].v, (int) (r1 - r0), memory_order_release);
            }
        }
    }
    // every thread (odd ones at once, even ones when their gate_up work is done): activate and quantize a finished
    // slot, then its down rows
    for (int s = 0; s < n_slots; s++) {
        float * dst_s = (float *) ((char *) mm_dn->data + s*mm_dn->nb[1]);
        if (eid[s] < 0) {
            if (ith == 0) {
                memset(dst_s, 0, nr_dn*sizeof(float));
            }
            continue;
        }
        // until slot s is done, help with the gate_up rows of slot s or a later one
        while (atomic_load_explicit(&gu_done[s].v, memory_order_acquire) < nr_gu) {
            bool helped = false;
            for (int t = s; t < n_slots && !helped; t++) {
                if (eid[t] < 0 || atomic_load_explicit(&gu_next[t].v, memory_order_relaxed) >= nch_gu) {
                    continue;
                }
                const int cg = atomic_fetch_add_explicit(&gu_next[t].v, 1, memory_order_relaxed);
                if (cg >= nch_gu) {
                    continue;
                }
                float * og = (float *) ((char *) mm_gu->data + t*mm_gu->nb[1]);
                const int64_t r0 = (int64_t) cg*rows, r1 = MIN(r0 + rows, nr_gu);
                ggml_cpu_moe_pipe_gate_up(w_gu, rp, eid[t], r0, r1, xq, og);
                atomic_fetch_add_explicit(&gu_done[t].v, (int) (r1 - r0), memory_order_release);
                helped = true;
            }
            if (!helped) {
                ggml_thread_cpu_relax();
            }
        }
        const float * gr = (const float *) ((const char *) gv->data + s*gv->nb[1]);
        const float * ur = (const float *) ((const char *) uv->data + s*uv->nb[1]);
        int c;
        while ((c = atomic_fetch_add_explicit(&act_next[s].v, 1, memory_order_relaxed)) < nch_act) {
            float tmp[GGML_MOE_PIPE_ACT_CHUNK];
            const int i0 = c*GGML_MOE_PIPE_ACT_CHUNK;
            for (int i = 0; i < GGML_MOE_PIPE_ACT_CHUNK; i++) {
                const float g   = gr[i0 + i];
                const float a   = tanhf(g*s1)*s2;
                const float sg  = 1.f / (1.f + expf(-g));
                const float act = a*sg;
                const float b   = tanhf(ur[i0 + i]*s3)*s4;
                tmp[i] = act*b;
            }
            type_traits_cpu[vt_dn].from_float(tmp, hq + s*hq_row + (i0/ggml_blck_size(vt_dn))*ggml_type_size(vt_dn), GGML_MOE_PIPE_ACT_CHUNK);
            atomic_fetch_add_explicit(&act_done[s].v, 1, memory_order_release);
        }
        while (atomic_load_explicit(&act_done[s].v, memory_order_acquire) < nch_act) {
            ggml_thread_cpu_relax();
        }
        const char * w = (const char *) w_dn->data + eid[s]*w_dn->nb[2];
        while ((c = atomic_fetch_add_explicit(&dn_next[s].v, 1, memory_order_relaxed)) < nch_dn) {
            const int64_t r0 = (int64_t) c*rows, r1 = MIN(r0 + rows, nr_dn);
            for (int64_t r = r0; r < r1; r++) {
                dot_dn(n_ff, &dst_s[r], 0, w + r*w_dn->nb[1], 0, hq + s*hq_row, 0, 1);
            }
        }
    }
    GGML_UNUSED(nth);
    return idx[11] - node_n;
}

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_MUL_MAT_ID && ggml_cpu_moe_pipeline_enabled()) {
        const int n_fused = ggml_cpu_try_fuse_moe_pipeline(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }

    if (node->op == GGML_OP_CONT && ggml_cpu_situ_fusion_enabled()) {
        const int n_fused = ggml_cpu_try_fuse_situ(cgraph, node_n, params);
        if (n_fused > 0) {
            return n_fused;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    int pending_last_moe_layer = -1;
    int64_t pending_last_moe_started_us = 0;
    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const bool profile_moe = node->op == GGML_OP_MOE_COLD && ggml_cpu_moe_profile_is_enabled();
        const int profile_layer = profile_moe ? node->op_params[0] : -1;
        const int64_t profile_started_us = profile_moe && state->ith == 0 ? ggml_time_us() : 0;

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
            if (profile_moe && state->ith == 0) {
                ggml_cpu_moe_profile_record(profile_layer, (uint64_t) (ggml_time_us() - profile_started_us));
            }
        } else if (profile_moe && state->ith == 0) {
            pending_last_moe_layer = profile_layer;
            pending_last_moe_started_us = profile_started_us;
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);
    if (state->ith == 0 && pending_last_moe_layer >= 0) {
        ggml_cpu_moe_profile_record(
                pending_last_moe_layer,
                (uint64_t) (ggml_time_us() - pending_last_moe_started_us));
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
