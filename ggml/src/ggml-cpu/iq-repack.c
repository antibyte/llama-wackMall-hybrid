#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#include "iq-repack.h"

#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)

#include <immintrin.h>

// 256 weights, w: low nibbles 0..31, high nibbles 32..63 of each 64
typedef struct {
    float   d;
    uint8_t scales[4]; // 4 bits per 32 weights
    uint8_t w[128];    // magnitude index, bit 3: sign
} block_iq_4bit;

// 256 weights, group g holds the weights 32 g .. 32 g + 31
typedef struct {
    float   d;
    uint8_t scales[8]; // 4 bits per 16 weights
    uint8_t m[64];     // magnitude index, 4 groups per 32 bytes
    uint8_t s[32];     // bit g of byte j: sign of weight j in group g
} block_iq_3bit;

typedef struct {
    float   d;
    int8_t  scales[8]; // per 32 weights, negative: the shift is negative
    uint8_t w[64];     // weight + 1, 4 groups per 32 bytes
} block_iq_2bit;

static_assert(sizeof(block_iq_4bit) == 136 && sizeof(block_iq_3bit) == 108 && sizeof(block_iq_2bit) == 76, "padding");

static inline float iq_hsum(const __m256 x) {
    // the order of hsum_float_8 in arch/x86/quants.c
    const __m128 res = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    const __m128 h   = _mm_add_ps(res, _mm_movehl_ps(res, res));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
}

// 32 sign bits to 0xff / 0
static inline __m256i iq_sign_mask(uint32_t bits) {
    const __m256i idx = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bit = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) bits), idx), bit), bit);
}

// the 7 stored signs of 8 weights, the 8th makes their number even
static inline uint32_t iq_signs_even(uint32_t s7) {
    return s7 | (uint32_t) (__builtin_popcount(s7) & 1) << 7;
}

static inline uint32_t iq_signs_4x7(uint32_t a) {
    return iq_signs_even(a & 127) | iq_signs_even((a >> 7) & 127) << 8 | iq_signs_even((a >> 14) & 127) << 16 |
           iq_signs_even((a >> 21) & 127) << 24;
}

static void iq_pack_4bit(const uint8_t * mag, const uint32_t * signs, const uint8_t * ls, int shift, float d, block_iq_4bit * o) {
    __m256i c[2];
    o->d = d;
    for (int g = 0; g < 4; ++g) {
        for (int h = 0; h < 2; ++h) {
            const int ib = 2*g + h;
            // the 8 levels are equally spaced but for the last one of IQ3_XXS: the index is the level without its low bits
            const __m256i m = _mm256_loadu_si256((const __m256i *) (mag + 32*ib));
            const __m256i i = _mm256_and_si256(_mm256_srli_epi16(m, shift), _mm256_set1_epi8(7));
            c[h] = _mm256_or_si256(i, _mm256_and_si256(iq_sign_mask(signs[ib]), _mm256_set1_epi8(8)));
        }
        _mm256_storeu_si256((__m256i *) (o->w + 32*g), _mm256_or_si256(c[0], _mm256_slli_epi16(c[1], 4)));
        o->scales[g] = (uint8_t) (ls[2*g] | ls[2*g + 1] << 4);
    }
}

static void iq_pack_3bit(const uint8_t * mag, const uint32_t * signs, float d, block_iq_3bit * o) {
    o->d = d;
    __m256i s = _mm256_setzero_si256();
    __m256i m[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
    for (int g = 0; g < 8; ++g) {
        // 8, 25, 43 -> 0, 1, 2
        const __m256i v = _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *) (mag + 32*g)), 4), _mm256_set1_epi8(3));
        m[g/4] = _mm256_or_si256(m[g/4], _mm256_slli_epi16(v, 2*(g%4)));
        s      = _mm256_or_si256(s, _mm256_and_si256(iq_sign_mask(signs[g]), _mm256_set1_epi8((char) (1 << g))));
    }
    _mm256_storeu_si256((__m256i *) o->m,        m[0]);
    _mm256_storeu_si256((__m256i *) (o->m + 32), m[1]);
    _mm256_storeu_si256((__m256i *) o->s,        s);
}

static void iq_repack_iq3_xxs(const block_iq3_xxs * x, block_iq_4bit * o) {
    uint32_t mag[64], signs[8];
    uint8_t ls[8];
    for (int i = 0; i < 64; ++i) {
        mag[i] = iq3xxs_grid[x->qs[i]];
    }
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t a;
        memcpy(&a, x->qs + QK_K/4 + 4*ib, 4);
        signs[ib] = iq_signs_4x7(a);
        ls[ib]    = (uint8_t) (a >> 28);
    }
    iq_pack_4bit((const uint8_t *) mag, signs, ls, 3, GGML_CPU_FP16_TO_FP32(x->d), o);
}

static void iq_repack_iq3_s(const block_iq3_s * x, block_iq_4bit * o) {
    uint32_t mag[64], signs[8];
    uint8_t ls[8];
    for (int i = 0; i < 64; ++i) {
        mag[i] = iq3s_grid[x->qs[i] | ((x->qh[i/8] >> (i%8)) & 1) << 8];
    }
    memcpy(signs, x->signs, sizeof(signs));
    for (int ib = 0; ib < 8; ++ib) {
        ls[ib] = (x->scales[ib/2] >> 4*(ib%2)) & 15;
    }
    iq_pack_4bit((const uint8_t *) mag, signs, ls, 1, GGML_CPU_FP16_TO_FP32(x->d), o);
}

static void iq_repack_iq2_xxs(const block_iq2_xxs * x, block_iq_3bit * o) {
    uint64_t mag[32];
    uint32_t signs[8];
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t a[2];
        memcpy(a, x->qs + 4*ib, 8);
        for (int l = 0; l < 4; ++l) {
            mag[4*ib + l] = iq2xxs_grid[(a[0] >> 8*l) & 255];
        }
        signs[ib]     = iq_signs_4x7(a[1]);
        o->scales[ib] = (uint8_t) ((a[1] >> 28)*0x11);
    }
    iq_pack_3bit((const uint8_t *) mag, signs, GGML_CPU_FP16_TO_FP32(x->d), o);
}

static void iq_repack_iq2_xs(const block_iq2_xs * x, block_iq_3bit * o) {
    uint64_t mag[32];
    uint32_t signs[8] = {0};
    for (int i = 0; i < 32; ++i) {
        mag[i]      = iq2xs_grid[x->qs[i] & 511];
        signs[i/4] |= iq_signs_even(x->qs[i] >> 9) << 8*(i%4);
    }
    memcpy(o->scales, x->scales, 8);
    iq_pack_3bit((const uint8_t *) mag, signs, GGML_CPU_FP16_TO_FP32(x->d), o);
}

static void iq_repack_iq2_s(const block_iq2_s * x, block_iq_3bit * o) {
    uint64_t mag[32];
    uint32_t signs[8];
    for (int i = 0; i < 32; ++i) {
        mag[i] = iq2s_grid[x->qs[i] | ((x->qh[i/4] >> 2*(i%4)) & 3) << 8];
    }
    memcpy(signs, x->qs + QK_K/8, sizeof(signs));
    memcpy(o->scales, x->scales, 8);
    iq_pack_3bit((const uint8_t *) mag, signs, GGML_CPU_FP16_TO_FP32(x->d), o);
}

static void iq_repack_iq1_s(const block_iq1_s * x, block_iq_2bit * o) {
    __m256i w[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t * qs = x->qs + 4*ib;
        const uint16_t  qh = x->qh[ib];
        const __m256i v = _mm256_set_epi64x(iq1s_grid[qs[3] | ((qh >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh << 2) & 0x700)],
                                            iq1s_grid[qs[1] | ((qh << 5) & 0x700)], iq1s_grid[qs[0] | ((qh << 8) & 0x700)]);
        w[ib/4] = _mm256_or_si256(w[ib/4], _mm256_slli_epi16(_mm256_add_epi8(v, _mm256_set1_epi8(1)), 2*(ib%4)));
        const int ls = 2*((qh >> 12) & 7) + 1;
        o->scales[ib] = (int8_t) (qh & 0x8000 ? -ls : ls);
    }
    o->d = GGML_CPU_FP16_TO_FP32(x->d);
    _mm256_storeu_si256((__m256i *) o->w,        w[0]);
    _mm256_storeu_si256((__m256i *) (o->w + 32), w[1]);
}

static inline __attribute__((always_inline)) void iq_dot_4bit(int n, float * s, const block_iq_4bit * x, const block_q8_K * y, const __m128i levels, float f) {
    const __m256i lut = _mm256_broadcastsi128_si256(levels);
    const __m256i m4  = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n/QK_K; ++i) {
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        for (int g = 0; g < 4; ++g) {
            const __m256i q  = _mm256_loadu_si256((const __m256i *) (x[i].w + 32*g));
            const __m256i a1 = _mm256_loadu_si256((const __m256i *) (y[i].qs + 64*g));
            const __m256i a2 = _mm256_loadu_si256((const __m256i *) (y[i].qs + 64*g + 32));
            const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m4));
            const __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));
            const __m256i p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(a1, w1));
            const __m256i p2 = _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(a2, w2));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(p1, _mm256_set1_epi16((short) (2*(x[i].scales[g] & 15) + 1))));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(p2, _mm256_set1_epi16((short) (2*(x[i].scales[g] >> 4) + 1))));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(x[i].d*y[i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sum1, sum2)), acc);
    }
    *s = f*iq_hsum(acc);
}

static void iq_dot_iq3_xxs(int n, float * s, const void * x, const void * y) {
    const __m128i levels = _mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62);
    iq_dot_4bit(n, s, (const block_iq_4bit *) x, (const block_q8_K *) y, levels, 0.25f);
}

static void iq_dot_iq3_s(int n, float * s, const void * x, const void * y) {
    const __m128i levels = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15);
    iq_dot_4bit(n, s, (const block_iq_4bit *) x, (const block_q8_K *) y, levels, 1.0f);
}

static void iq_dot_iq2(int n, float * s, const void * vx, const void * vy) {
    const block_iq_3bit * x = (const block_iq_3bit *) vx;
    const block_q8_K    * y = (const block_q8_K *) vy;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n/QK_K; ++i) {
        uint64_t sc;
        memcpy(&sc, x[i].scales, 8);
        // 16-bit scales of the first half of every group in the low lane, of the second half in the high one
        const __m128i sc8  = _mm_and_si128(_mm_set_epi64x((long long) (sc >> 4), (long long) sc), _mm_set1_epi8(15));
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_or_si128(_mm_slli_epi16(sc8, 1), _mm_set1_epi8(1)));
        const __m256i sign = _mm256_loadu_si256((const __m256i *) x[i].s);
        const __m256i q0   = _mm256_loadu_si256((const __m256i *) x[i].m);
        const __m256i q1   = _mm256_loadu_si256((const __m256i *) (x[i].m + 32));
        __m256i sum = _mm256_setzero_si256();
#define IQ2_GROUP(q, k, g) { \
            const __m256i w = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 2*(k)), m3)); \
            const __m256i a = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (y[i].qs + 32*(g))), \
                    _mm256_or_si256(_mm256_slli_epi16(sign, 7 - (g)), one)); \
            const __m256i l = _mm256_shuffle_epi8(sc16, _mm256_set1_epi16((2*(g) + 1) << 8 | 2*(g))); \
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), l)); \
        }
        IQ2_GROUP(q0, 0, 0)
        IQ2_GROUP(q0, 1, 1)
        IQ2_GROUP(q0, 2, 2)
        IQ2_GROUP(q0, 3, 3)
        IQ2_GROUP(q1, 0, 4)
        IQ2_GROUP(q1, 1, 5)
        IQ2_GROUP(q1, 2, 6)
        IQ2_GROUP(q1, 3, 7)
#undef IQ2_GROUP
        acc = _mm256_fmadd_ps(_mm256_set1_ps(x[i].d*y[i].d), _mm256_cvtepi32_ps(sum), acc);
    }
    *s = 0.125f*iq_hsum(acc);
}

static void iq_dot_iq1_s(int n, float * s, const void * vx, const void * vy) {
    const block_iq_2bit * x = (const block_iq_2bit *) vx;
    const block_q8_K    * y = (const block_q8_K *) vy;
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    __m256 acc  = _mm256_setzero_ps();
    float  acc1 = 0;
    for (int i = 0; i < n/QK_K; ++i) {
        const __m128i sc    = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *) x[i].scales));
        const __m256i sc2   = _mm256_set_m128i(_mm_unpackhi_epi16(sc, sc), _mm_unpacklo_epi16(sc, sc));
        const __m256i shift = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y[i].bsums), sc2);
        const __m256i l16   = _mm256_broadcastsi128_si256(_mm_abs_epi16(sc));
        const __m256i q0    = _mm256_loadu_si256((const __m256i *) x[i].w);
        const __m256i q1    = _mm256_loadu_si256((const __m256i *) (x[i].w + 32));
        __m256i sum = _mm256_setzero_si256();
#define IQ1_GROUP(q, k, g) { \
            const __m256i a = _mm256_loadu_si256((const __m256i *) (y[i].qs + 32*(g))); \
            const __m256i w = _mm256_and_si256(_mm256_srli_epi16(q, 2*(k)), m3); \
            const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(w, a), _mm256_maddubs_epi16(one, a)); \
            const __m256i l = _mm256_shuffle_epi8(l16, _mm256_set1_epi16((2*(g) + 1) << 8 | 2*(g))); \
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(p, l)); \
        }
        IQ1_GROUP(q0, 0, 0)
        IQ1_GROUP(q0, 1, 1)
        IQ1_GROUP(q0, 2, 2)
        IQ1_GROUP(q0, 3, 3)
        IQ1_GROUP(q1, 0, 4)
        IQ1_GROUP(q1, 1, 5)
        IQ1_GROUP(q1, 2, 6)
        IQ1_GROUP(q1, 3, 7)
#undef IQ1_GROUP
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(shift), _mm256_extracti128_si256(shift, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1));
        const float d = y[i].d*x[i].d;
        acc   = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum), acc);
        acc1 += d*(float) _mm_cvtsi128_si32(h);
    }
    *s = iq_hsum(acc) + IQ1S_DELTA*acc1;
}

size_t ggml_iq_repack_row_size(enum ggml_type type, int64_t n) {
    if (n % QK_K != 0) {
        return 0;
    }
    switch (type) {
        case GGML_TYPE_IQ1_S:   return (size_t) (n/QK_K)*sizeof(block_iq_2bit);
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return (size_t) (n/QK_K)*sizeof(block_iq_3bit);
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:   return (size_t) (n/QK_K)*sizeof(block_iq_4bit);
        default:                return 0;
    }
}

ggml_iq_repack_dot_t ggml_iq_repack_dot(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return iq_dot_iq1_s;
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return iq_dot_iq2;
        case GGML_TYPE_IQ3_XXS: return iq_dot_iq3_xxs;
        case GGML_TYPE_IQ3_S:   return iq_dot_iq3_s;
        default:                return NULL;
    }
}

void ggml_iq_repack_row(enum ggml_type type, const void * src, void * dst, int64_t n) {
    for (int64_t i = 0; i < n/QK_K; ++i) {
        switch (type) {
            case GGML_TYPE_IQ1_S:   iq_repack_iq1_s  ((const block_iq1_s   *) src + i, (block_iq_2bit *) dst + i); break;
            case GGML_TYPE_IQ2_XXS: iq_repack_iq2_xxs((const block_iq2_xxs *) src + i, (block_iq_3bit *) dst + i); break;
            case GGML_TYPE_IQ2_XS:  iq_repack_iq2_xs ((const block_iq2_xs  *) src + i, (block_iq_3bit *) dst + i); break;
            case GGML_TYPE_IQ2_S:   iq_repack_iq2_s  ((const block_iq2_s   *) src + i, (block_iq_3bit *) dst + i); break;
            case GGML_TYPE_IQ3_XXS: iq_repack_iq3_xxs((const block_iq3_xxs *) src + i, (block_iq_4bit *) dst + i); break;
            case GGML_TYPE_IQ3_S:   iq_repack_iq3_s  ((const block_iq3_s   *) src + i, (block_iq_4bit *) dst + i); break;
            default: GGML_ABORT("no repacked form of %s", ggml_type_name(type));
        }
    }
}

#else

size_t ggml_iq_repack_row_size(enum ggml_type type, int64_t n) {
    (void) type;
    (void) n;
    return 0;
}

ggml_iq_repack_dot_t ggml_iq_repack_dot(enum ggml_type type) {
    (void) type;
    return NULL;
}

void ggml_iq_repack_row(enum ggml_type type, const void * src, void * dst, int64_t n) {
    (void) src;
    (void) dst;
    (void) n;
    GGML_ABORT("no repacked form of %s", ggml_type_name(type));
}

#endif
