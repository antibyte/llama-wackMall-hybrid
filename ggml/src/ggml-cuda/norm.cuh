#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [mul] -> l2_norm -> scale (GGML_CUDA_L2_CLIP_FUSION); mul may be nullptr
void ggml_cuda_op_l2_norm_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, const ggml_tensor * l2, ggml_tensor * sc);

// rms_norm(x * silu(gate)) * w (GGML_CUDA_NORM_GATE_FUSION)
struct ggml_cuda_norm_gated;
void ggml_cuda_op_rms_norm_gated(ggml_backend_cuda_context & ctx, const ggml_cuda_norm_gated & info);
