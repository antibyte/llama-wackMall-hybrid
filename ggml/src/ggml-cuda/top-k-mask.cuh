#include "common.cuh"

// top-k sparse attention mask (ggml_top_k_mask): -inf everywhere except the cells of the live picks and the extra cells
void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
