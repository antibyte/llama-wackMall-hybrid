#include "llama-direct-upload.h"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

int llama_upload_threads() {
#if defined(__linux__)
    static const int n = [] {
        const char * env = getenv("LLAMA_LOAD_THREADS");
        return env ? std::max(0, std::min(64, atoi(env))) : 0;
    }();
    return n;
#else
    return 0;
#endif
}

#if defined(__linux__)

static bool in_page_cache(const void * src, size_t size, std::vector<unsigned char> & vec) {
    const uintptr_t mask = (uintptr_t) sysconf(_SC_PAGESIZE) - 1;
    const uintptr_t b = (uintptr_t) src & ~mask;
    const uintptr_t e = ((uintptr_t) src + size + mask) & ~mask;
    vec.resize((e - b)/(mask + 1));
    if (mincore((void *) b, e - b, vec.data()) != 0) {
        return false;
    }
    const size_t n = std::count_if(vec.begin(), vec.end(), [](unsigned char v) { return (v & 1) != 0; });
    return n + n/16 >= vec.size(); // a few missing pages fault in
}

void llama_upload(const std::vector<llama_upload_job> & jobs) {
    constexpr size_t chunk = 4*1024*1024;
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);

    std::map<int, int> direct;
    std::vector<llama_upload_job> parts;
    for (const llama_upload_job & j : jobs) {
        if (direct.find(j.fd) == direct.end()) {
            char path[64];
            snprintf(path, sizeof(path), "/proc/self/fd/%d", j.fd);
            direct[j.fd] = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        }
        for (size_t at = 0; at < j.size;) {
            // the parts end at page borders of the file, so that no page is read twice
            const size_t n = std::min(j.size - at, chunk - (size_t) ((j.file_offs + at) % page));
            parts.push_back({j.dst, j.dst_offs + at, (const char *) j.src + at, direct[j.fd], j.file_offs + at, n});
            at += n;
        }
    }

    std::atomic<size_t> next{0};
    auto work = [&]() {
        std::unique_ptr<char, void (*)(void *)> buf((char *) aligned_alloc(page, chunk), free);
        std::vector<unsigned char> vec;
        for (size_t i = next++; i < parts.size(); i = next++) {
            const llama_upload_job & p = parts[i];
            const size_t lead = (size_t) (p.file_offs % page);
            const size_t need = lead + p.size;
            const size_t size = (need + page - 1) & ~(page - 1);
            bool ok = buf && p.fd >= 0 && size <= chunk && !in_page_cache(p.src, p.size, vec);
            for (size_t done = 0; ok && done < need;) {
                const ssize_t r = pread(p.fd, buf.get() + done, size - done, (off_t) (p.file_offs - lead + done));
                ok = r > 0;
                done += ok ? (size_t) r : 0;
            }
            ggml_backend_tensor_set(p.dst, ok ? buf.get() + lead : p.src, p.dst_offs, p.size);
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < std::min<size_t>(std::max(1, llama_upload_threads()), parts.size()); t++) {
        threads.emplace_back(work);
    }
    work();
    for (std::thread & t : threads) {
        t.join();
    }
    for (const auto & it : direct) {
        if (it.second >= 0) {
            close(it.second);
        }
    }
}

#else

void llama_upload(const std::vector<llama_upload_job> & jobs) {
    for (const llama_upload_job & j : jobs) {
        ggml_backend_tensor_set(j.dst, j.src, j.dst_offs, j.size);
    }
}

#endif
