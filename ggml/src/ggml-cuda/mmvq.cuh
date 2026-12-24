#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// true if the matvec kernels of this type have the scale, scale + add, relu^2 and part conv epilogues
bool ggml_cuda_mmvq_more_epilogues(ggml_type type);

// dst = bias + src0*src1 for Q6_K rows of 256 or 512 values and one column (the way back from a low rank). The kernel
// quantizes src1 itself; q8_1_tensor: also write the q8_1 copy of dst for the matvecs that read this tensor.
bool ggml_cuda_can_mul_mat_vec_q_narrow(const ggml_tensor * mm);
void ggml_cuda_mul_mat_vec_q_narrow(ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm, const ggml_tensor * bias, ggml_tensor * dst, const ggml_tensor * q8_1_tensor);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
