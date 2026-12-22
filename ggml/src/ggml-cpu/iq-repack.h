#pragma once

#include "ggml.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Wider lossless forms of the IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S rows. The stock dot products look up every
// 4 or 8 weights in a grid, which keeps the cores busy while the RAM waits. Here every weight has its own bits:
//   IQ3_*  4 bits, sign and one of 8 magnitudes
//   IQ2_*  2 bits for one of 3 magnitudes, 1 sign bit
//   IQ1_S  2 bits, -1 0 1
// The rows take 1.2 to 1.6 times the memory. The dot products return the bits of the stock ones.

typedef void (*ggml_iq_repack_dot_t)(int n, float * s, const void * x, const void * y); // y: Q8_K

// 0: no such form for this type or CPU
size_t               ggml_iq_repack_row_size(enum ggml_type type, int64_t n);
ggml_iq_repack_dot_t ggml_iq_repack_dot     (enum ggml_type type);
void                 ggml_iq_repack_row     (enum ggml_type type, const void * src, void * dst, int64_t n);

#ifdef __cplusplus
}
#endif
