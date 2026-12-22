#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;

// Uploads of mapped weights to the GPU with several reads in flight.
//
// A copy from the mapping faults its pages in one readahead window at a time: about 0.6-0.9 GB/s from an NVMe drive that
// delivers 3.5 GB/s. The pages also stay in the page cache, although only the GPU needs them.
//
//   LLAMA_LOAD_THREADS   threads that read such weights with O_DIRECT, default 0 = copies from the mapping (Linux only).
//                        Ranges that are in the page cache already are copied from there.
struct llama_upload_job {
    ggml_tensor * dst;
    size_t        dst_offs;
    const void *  src;       // address in the mapping
    int           fd;
    uint64_t      file_offs; // of src
    size_t        size;
};

int llama_upload_threads();

// returns when all data has arrived
void llama_upload(const std::vector<llama_upload_job> & jobs);
