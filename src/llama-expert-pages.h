#pragma once

#include <cstdint>
#include <vector>

#include "ggml-backend.h"

struct llama_model;

// Page cache of a model that is larger than RAM, managed per expert.
//
// The kernel reclaims single 4 KiB pages. With experts of a few MiB that leaves thousands of them half resident:
// their pages fill the RAM, and each use still waits for the disk. With LLAMA_EXPERT_PAGES=1 a helper thread evicts
// whole experts before the kernel has to reclaim. The one with the lowest expected use goes first.
//
//   LLAMA_EXPERT_PAGES              1: on (Linux, mmapped weights), default 0
//   LLAMA_EXPERT_PAGES_FREE_MIB     RAM to keep free, default 1536: less wakes the reclaim of the kernel
//   LLAMA_EXPERT_PAGES_OTHER_MIB    page cache of other files to spare, default 2048: the kernel reclaims what is older
//   LLAMA_EXPERT_PAGES_DECAY        weight of a use after each token, default 0.99
//   LLAMA_EXPERT_PAGES_PRIOR        weight of the heat file in the expected use, default 0.3
//   LLAMA_EXPERT_PAGES_WARM_GIB     read the experts with the highest heat at startup, up to this size, default 0
//   LLAMA_EXPERT_PAGES_DROP_DIRS    dir[:dir]: at the start, files of 64 MiB and more below these directories leave the page
//                                   cache unless a process maps them, default none. After a switch from another large
//                                   model the kernel would keep its pages and reclaim the new ones first.
//   LLAMA_EXPERT_PAGES_IO_THREADS   threads that read the predicted experts of the next layer, default 2
//                                   (LLAMA_EXPERT_PAGE_PREFETCH sets how many experts per token)
//   LLAMA_EXPERT_PAGES_STREAM_MIB   pinned RAM for prompt batches whose experts run on the GPU, default 0 = off:
//                                   reads ahead of the uploads, cached experts from the page cache and the others
//                                   past it, so the cache keeps what the answer needs. Allocated while a prompt runs.
//                                   Experts of the warm-up that are still missing enter the cache on the way.
//   LLAMA_EXPERT_PAGES_STREAM_THREADS  threads that read for it, default 4
//   LLAMA_EXPERT_PAGES_STREAM_ALL_TOKENS  batches from this size read all experts ahead of the selection, default 1024;
//                                   smaller ones wait for the selection of each layer and read only its experts
//
// The memory stays reclaimable page cache: when other processes need RAM, the limit follows.
namespace llama_expert_pages {

struct layer {
    std::vector<const ggml_tensor *> weights;   // the tensors that hold the slabs of one expert
    std::vector<float>               heat;      // [n_expert] uses in the heat file
    std::vector<uint8_t>             on_device; // [n_expert] the GPU holds a copy at startup
    std::vector<float>               bias;      // [n_expert] added to the router probabilities, may be empty
};

bool requested();

// LLAMA_EXPERT_PAGES_DROP_DIRS, in a thread of its own while the weights load: fds are the files of the model
void drop_other_files(const std::vector<int> & fds);

void init(const llama_model & model, std::vector<layer> && layers);

bool active();

// reads the top_m experts of one token that are cold and not cached, from the router logits of a prediction
void prefetch(const void * weight, const float * logits, const int32_t * cold, int top_m);

struct copy_job {
    void *       dst;
    const void * src;
    size_t       size;
};

// copies from the mapped weights with several threads; experts that are not cached come from the disk past the page cache
void copy(const std::vector<copy_job> & jobs);

// lets the scheduler take the expert weights of prompt batches from the read stream
void attach_reader(ggml_backend_sched_t sched);

// before the weights are unmapped, nullptr: any model
void stop(const llama_model * model);

}
