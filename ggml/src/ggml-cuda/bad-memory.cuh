#pragma once

// GGML_CUDA_BAD_MEMORY="0x55e36a44,..." (default empty): physical addresses of faulty memory on the first card.
// Holds the 64 KiB page of each one until the process ends. Call before the first CUDA allocation.
void ggml_cuda_hold_bad_memory();
