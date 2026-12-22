#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// raw_post: post = scale*sigmoid(raw_post) + bias of this SCALE node is computed inside
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * raw_post = nullptr);
// scale -> silu(leading columns), and the q8_1 copy of the silu result for the matvec behind it (q8_1 may be null)
void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, ggml_tensor * silu, void * q8_1);
