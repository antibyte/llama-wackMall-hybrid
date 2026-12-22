#include "llama-expert-pages.h"

#include "llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace llama_expert_pages {

static double env_number(const char * name, double fallback, double lo, double hi) {
    const char * e = getenv(name);
    if (!e || !e[0]) {
        return fallback;
    }
    char * end = nullptr;
    const double v = strtod(e, &end);
    if (*end != 0 || !(v >= lo && v <= hi)) {
        fprintf(stderr, "expert_pages: invalid %s='%s'; expected %g..%g\n", name, e, lo, hi);
        return fallback;
    }
    return v;
}

bool requested() {
#if defined(__linux__)
    return env_number("LLAMA_EXPERT_PAGES", 0, 0, 1) != 0;
#else
    return false;
#endif
}

#if defined(__linux__)

struct expert {
    std::atomic<double>   score{0.0}; // decayed uses per token, in units of state::gain
    std::atomic<uint32_t> tick{0};    // last layer step that used it
    std::atomic<bool>     cached{false};
    float                 prior = 0.0f;
    bool                  warm  = false; // part of the warm-up
};

// Expert weights of a prompt batch on their way from the disk to the GPU. The units of a graph pass through a ring of
// pinned slots: unit u uses slot u % n_slots once the upload of unit u - n_slots is done.
struct stream {
    struct unit {
        const ggml_tensor * weight;
        int                 il;
        int                 first; // experts first .. first + n - 1
        int                 n;
        size_t              pad;   // bytes of the next expert: the GPU kernels read past the last one of a run
        bool                ready;

        size_t size() const { return (size_t) n*weight->nb[2] + pad; }
    };
    size_t                   budget    = 0;
    int                      n_threads = 4;
    size_t                   slot_size = 0;
    size_t                   n_slots   = 0;
    ggml_backend_buffer_t    buffer    = nullptr;
    char *                   base      = nullptr;
    std::vector<ggml_backend_event_t> events;  // [n_slots] upload done
    std::vector<uint8_t>     used;             // [n_slots] the event was recorded

    std::mutex               mutex;
    std::condition_variable  cv_read;
    std::condition_variable  cv_ready;
    std::vector<const ggml_tensor *> weights;  // of the current graph
    std::vector<unit>        units;
    std::vector<std::pair<size_t, size_t>> range; // [n_weights] units of each weight, first > last: not known yet
    std::vector<int64_t>     counts;           // scratch: selections per expert
    int64_t                  all_tokens = 0;   // batches from this size read all experts ahead
    int64_t                  n_tokens   = 0;
    size_t                   n_taken    = 0;   // units the readers started
    size_t                   n_uploaded = 0;   // units whose copies are queued
    int                      n_reading  = 0;
    bool                     active     = false;
    bool                     quit       = false;
    int64_t                  t_end      = 0;
    std::vector<std::thread> threads;

    std::atomic<uint64_t> b_cache{0};
    std::atomic<uint64_t> b_disk{0};
    int64_t               wait_us  = 0;
    uint64_t              n_graphs = 0;
};

struct state {
    const llama_model * model = nullptr;
    stream              st;
    std::vector<layer>  layers;
    int                 n_expert = 0;
    size_t              bytes    = 0; // largest expert
    double              decay    = 0.99;
    double              keep_free  = 0;
    double              keep_other = 0;
    double              warm     = 0;
    std::vector<expert> experts;      // layers x n_expert
    std::unordered_map<const void *, std::pair<int, int>> by_data; // weight data -> layer, index of the weight
    std::map<uintptr_t, std::pair<const ggml_tensor *, int>> by_addr; // the same as address ranges -> weight, layer

    // written by the compute thread that runs the hook
    int                   cur_layer = -1;
    std::vector<float>    prob;       // scratch of prefetch()
    std::vector<float>    group_sum;
    std::atomic<uint32_t> tick{16};
    std::atomic<double>   gain{1.0};
    std::atomic<int64_t>  t_batch{0}; // time of the last prompt batch and of the last small batch
    std::atomic<int64_t>  t_small{0};

    std::atomic<int64_t> n_cached{0};
    std::atomic<int64_t> limit{INT64_MAX}; // experts
    std::atomic<double>  level{0.0};       // expected use of the last evicted expert

    std::mutex              mutex;
    std::condition_variable cv;
    std::atomic<bool>       quit{false};
    std::thread             helper;

    // predicted experts for the I/O threads
    std::mutex               io_mutex;
    std::condition_variable  io_cv;
    std::vector<uint32_t>    io_queue;
    std::vector<std::thread> io_threads;

    std::mutex                   direct_mutex;
    std::unordered_map<int, int> direct; // fd of the loader -> fd that bypasses the page cache

    std::atomic<uint64_t> n_predicted{0};
    std::atomic<uint64_t> n_evicted{0};
    std::atomic<uint64_t> n_lost{0};
    std::atomic<uint64_t> n_warm{0};
    std::atomic<uint64_t> evict_us{0};
};

static std::unique_ptr<state> g_state;
static std::atomic<state *>   g_hook_state{nullptr};

using resolver_fn = bool (*)(const void *, int *, uint64_t *);

static int64_t time_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static size_t page_size() {
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    return page;
}

// only the pages that lie completely inside the range
static void drop_range(uintptr_t begin, uintptr_t end, int fd, uint64_t offset) {
    const uintptr_t mask = page_size() - 1;
    const uintptr_t b = (begin + mask) & ~mask;
    const uintptr_t e = end & ~mask;
    if (b >= e) {
        return;
    }
    // mapped pages do not leave the page cache
    madvise((void *) b, e - b, MADV_DONTNEED);
    posix_fadvise(fd, (off_t) (offset + (b - begin)), (off_t) (e - b), POSIX_FADV_DONTNEED);
}

static resolver_fn g_resolver = nullptr;
static void (*g_slab_evicted)(const void *) = nullptr;

static void evict(state & s, size_t i) {
    const layer & L = s.layers[i/s.n_expert];
    for (const ggml_tensor * w : L.weights) {
        int fd = -1;
        uint64_t offset = 0;
        const uintptr_t addr = (uintptr_t) w->data + (i % s.n_expert)*w->nb[2];
        if (g_resolver((const void *) addr, &fd, &offset)) {
            drop_range(addr, addr + w->nb[2], fd, offset);
        }
        if (g_slab_evicted) {
            g_slab_evicted((const void *) addr);
        }
    }
}

// every use counts as uses per token, so a prompt batch and a single token fit together:
// a batch of n tokens weighs as much as n tokens that use the expert at the same rate
static void score_use(state * s, int il, const int64_t * counts, int64_t n_tokens, bool score) {
    if (il != s->cur_layer) {
        s->tick.fetch_add(1, std::memory_order_relaxed);
        if (il < s->cur_layer) {
            double gain = s->gain.load(std::memory_order_relaxed)*std::pow(s->decay, -(double) std::min<int64_t>(n_tokens, 4096));
            if (gain > 1e40) {
                for (expert & e : s->experts) {
                    e.score.store(e.score.load(std::memory_order_relaxed)/gain, std::memory_order_relaxed);
                }
                gain = 1.0;
            }
            s->gain.store(gain, std::memory_order_relaxed);
        }
        s->cur_layer = il;
        (n_tokens > 8 ? s->t_batch : s->t_small).store(time_ms(), std::memory_order_relaxed);
    }
    const uint32_t tick  = s->tick.load(std::memory_order_relaxed);
    const double   add   = s->gain.load(std::memory_order_relaxed)*
            (1.0 - std::pow(s->decay, (double) n_tokens))/(1.0 - s->decay)/(double) n_tokens;
    expert * row = s->experts.data() + (size_t) il*s->n_expert;
    for (int e = 0; e < s->n_expert; e++) {
        if (counts[e] == 0) {
            continue;
        }
        row[e].tick.store(tick, std::memory_order_relaxed);
        if (score) {
            row[e].score.store(row[e].score.load(std::memory_order_relaxed) + add*(double) counts[e], std::memory_order_relaxed);
        }
    }
}

// the experts that a CPU op reads
static void on_use(const void * data, const int64_t * counts, int n_expert, int64_t n_tokens, bool whole) {
    state * s = g_hook_state.load(std::memory_order_acquire);
    if (!s || n_tokens <= 0) {
        return;
    }
    const auto it = s->by_data.find(data);
    if (it == s->by_data.end() || n_expert != s->n_expert) {
        return;
    }
    const int il = it->second.first;
    score_use(s, il, counts, n_tokens, whole || it->second.second == 0); // separate gate, up and down nodes: once
    expert * row = s->experts.data() + (size_t) il*n_expert;
    int64_t fresh = 0;
    for (int e = 0; e < n_expert; e++) {
        if (counts[e] == 0) {
            continue;
        }
        if (!row[e].cached.exchange(true, std::memory_order_relaxed)) {
            fresh++;
        }
    }
    if (fresh > 0 && s->n_cached.fetch_add(fresh, std::memory_order_relaxed) + fresh > s->limit.load(std::memory_order_relaxed)) {
        s->cv.notify_one();
    }
}

// what the model may keep: free RAM and the page cache of all files, without the RAM to keep free and the cache of other files
static void update_limit(state & s) {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return;
    }
    char line[128];
    double free_kib = 0;
    double file_kib = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "MemFree: %llu", &v) == 1) {
            free_kib = (double) v;
        } else if (sscanf(line, "Active(file): %llu", &v) == 1 || sscanf(line, "Inactive(file): %llu", &v) == 1) {
            file_kib += (double) v;
        }
    }
    fclose(f);
    const double other = file_kib*1024.0 - (double) s.n_cached.load(std::memory_order_relaxed)*(double) s.bytes;
    const double room  = (free_kib + file_kib)*1024.0 - s.keep_free - std::min(std::max(other, 0.0), s.keep_other);
    s.limit.store((int64_t) std::max(0.0, room/(double) s.bytes), std::memory_order_relaxed);
}

static void evict_surplus(state & s, std::vector<std::pair<double, uint32_t>> & cands) {
    int64_t over = s.n_cached.load(std::memory_order_relaxed) - s.limit.load(std::memory_order_relaxed);
    if (over <= 0) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t tick = s.tick.load(std::memory_order_relaxed);
    const double   gain = s.gain.load(std::memory_order_relaxed);
    cands.clear();
    for (size_t i = 0; i < s.experts.size(); i++) {
        const expert & e = s.experts[i];
        // the current layer step and the one before may still read their experts
        if (e.cached.load(std::memory_order_relaxed) && (int32_t) (tick - e.tick.load(std::memory_order_relaxed)) >= 2) {
            cands.push_back({e.score.load(std::memory_order_relaxed) + gain*e.prior, (uint32_t) i});
        }
    }
    const size_t n = std::min<size_t>({(size_t) over + 8, 64, cands.size()});
    if (n < cands.size()) {
        std::nth_element(cands.begin(), cands.begin() + n, cands.end());
        s.level.store(cands[n].first/gain, std::memory_order_relaxed);
    }
    for (size_t k = 0; k < n && !s.quit.load(std::memory_order_relaxed); k++) {
        s.experts[cands[k].second].cached.store(false, std::memory_order_relaxed);
        s.n_cached.fetch_sub(1, std::memory_order_relaxed);
        evict(s, cands[k].second);
    }
    s.n_evicted += n;
    s.evict_us  += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}

// the kernel may have reclaimed parts of an expert: free the rest, it needs a read anyway
static void check_reclaimed(state & s, size_t & cursor, int n) {
    std::vector<unsigned char> vec;
    const uintptr_t mask = page_size() - 1;
    for (int k = 0; k < n; k++, cursor = (cursor + 1) % s.experts.size()) {
        expert & e = s.experts[cursor];
        if (!e.cached.load(std::memory_order_relaxed) ||
                (int32_t) (s.tick.load(std::memory_order_relaxed) - e.tick.load(std::memory_order_relaxed)) < 2) {
            continue;
        }
        size_t missing = 0;
        for (const ggml_tensor * w : s.layers[cursor/s.n_expert].weights) {
            const uintptr_t addr = (uintptr_t) w->data + (cursor % s.n_expert)*w->nb[2];
            const uintptr_t b = (addr + mask) & ~mask;
            const uintptr_t t = (addr + w->nb[2]) & ~mask;
            vec.resize((t - b)/page_size());
            if (mincore((void *) b, t - b, vec.data()) == 0) {
                missing += std::count_if(vec.begin(), vec.end(), [](unsigned char v) { return (v & 1) == 0; });
            }
        }
        if (missing > 0 && e.cached.exchange(false, std::memory_order_relaxed)) {
            s.n_cached.fetch_sub(1, std::memory_order_relaxed);
            s.n_lost++;
            evict(s, cursor);
        }
    }
}

// the page cache still holds everything the loader copied to the GPU
static void drop_device_weights(state & s) {
    std::vector<std::pair<uintptr_t, uintptr_t>> host;
    for (const auto & it : s.model->tensors_by_name) {
        const ggml_tensor * t = it.second;
        if (t->buffer && t->data && ggml_backend_buffer_is_host(t->buffer)) {
            host.push_back({(uintptr_t) t->data, (uintptr_t) t->data + ggml_nbytes(t)});
        }
    }
    std::sort(host.begin(), host.end());
    size_t total = 0;
    for (size_t i = 0; i + 1 < host.size(); i++) {
        const uintptr_t b = host[i].second;
        const uintptr_t e = host[i + 1].first;
        int fd0 = -1, fd1 = -1;
        uint64_t o0 = 0, o1 = 0;
        // a gap between two weights of the same file
        if (e <= b || !g_resolver((const void *) (b - 1), &fd0, &o0) || !g_resolver((const void *) e, &fd1, &o1) ||
                fd0 != fd1 || o1 - o0 != e - (b - 1)) {
            continue;
        }
        drop_range(b, e, fd0, o0 + 1);
        total += e - b;
    }
    for (size_t i = 0; i < s.experts.size(); i++) {
        const layer & L = s.layers[i/s.n_expert];
        if (!L.on_device.empty() && L.on_device[i % s.n_expert] && !s.experts[i].cached.load(std::memory_order_relaxed)) {
            evict(s, i);
            total += s.bytes;
        }
    }
    fprintf(stderr, "expert_pages: %.2f GiB of weights on the GPU left the page cache\n", (double) total/(1ull << 30));
}

static double cached_gib() {
    FILE * f = fopen("/proc/meminfo", "r");
    char line[128];
    unsigned long long v = 0;
    while (f && fgets(line, sizeof(line), f) && sscanf(line, "Cached: %llu", &v) != 1) {}
    if (f) {
        fclose(f);
    }
    return (double) v/(1 << 20);
}

// the page cache of other models, see LLAMA_EXPERT_PAGES_DROP_DIRS
static std::atomic<bool> g_drop_quit{false};
static struct drop_thread : std::thread {
    ~drop_thread() { // a load that failed never reaches the helper thread
        g_drop_quit = true;
        if (joinable()) {
            join();
        }
    }
} g_drop_thread;

static void drop_main(const std::string & dirs, const std::set<std::pair<dev_t, ino_t>> & own) {
    struct stat st;
    const double  before = cached_gib();
    const int64_t t0     = time_ms();
    int n_files = 0;
    std::stringstream list(dirs);
    for (std::string dir; std::getline(list, dir, ':');) {
        std::error_code ec;
        const auto opts = std::filesystem::directory_options::skip_permission_denied;
        for (auto it = std::filesystem::recursive_directory_iterator(dir, opts, ec);
                !ec && it != std::filesystem::recursive_directory_iterator() && !g_drop_quit.load(std::memory_order_relaxed); it.increment(ec)) {
            if (stat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (64 << 20) || own.count({st.st_dev, st.st_ino})) {
                continue;
            }
            const int fd = open(it->path().c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); // mapped pages stay
                close(fd);
                n_files++;
            }
        }
    }
    fprintf(stderr, "expert_pages: %d other model files left the page cache (%.1f GiB in %.1f s)\n", n_files,
            std::max(0.0, before - cached_gib()), (double) (time_ms() - t0)/1e3);
}

void drop_other_files(const std::vector<int> & fds) {
    const char * dirs = getenv("LLAMA_EXPERT_PAGES_DROP_DIRS");
    if (!requested() || !dirs || !dirs[0] || g_drop_thread.joinable()) {
        return;
    }
    std::set<std::pair<dev_t, ino_t>> own;
    struct stat st;
    for (const int fd : fds) {
        if (fstat(fd, &st) == 0) {
            own.insert({st.st_dev, st.st_ino});
        }
    }
    g_drop_quit = false;
    static_cast<std::thread &>(g_drop_thread) = std::thread(drop_main, std::string(dirs), own);
}

static void drop_join() {
    if (g_drop_thread.joinable()) {
        g_drop_thread.join();
    }
}

static void warm_expert(state & s, size_t i) {
    const uintptr_t mask   = page_size() - 1;
    const uintptr_t window = 128*1024; // the kernel reads one readahead window per call
    for (const ggml_tensor * w : s.layers[i/s.n_expert].weights) {
        const uintptr_t addr = (uintptr_t) w->data + (i % s.n_expert)*w->nb[2];
        const uintptr_t b = addr & ~mask;
        int fd = -1;
        uint64_t offset = 0;
        if (!g_resolver((const void *) b, &fd, &offset)) {
            continue;
        }
        for (uintptr_t c = b; c < addr + w->nb[2]; c += window) {
            posix_fadvise(fd, (off_t) (offset + (c - b)), (off_t) std::min<uintptr_t>(window, addr + w->nb[2] - c), POSIX_FADV_WILLNEED);
        }
    }
}

static void io_main(state & s) {
    std::unique_lock<std::mutex> lock(s.io_mutex);
    while (true) {
        s.io_cv.wait(lock, [&] { return s.quit.load(std::memory_order_relaxed) || !s.io_queue.empty(); });
        if (s.quit.load(std::memory_order_relaxed)) {
            return;
        }
        const uint32_t i = s.io_queue.back();
        s.io_queue.pop_back();
        lock.unlock();
        warm_expert(s, i);
        lock.lock();
    }
}

bool active() {
    return g_hook_state.load(std::memory_order_acquire) != nullptr;
}

void prefetch(const void * weight, const float * logits, const int32_t * cold, int top_m) {
    state * s = g_hook_state.load(std::memory_order_acquire);
    if (!s || top_m <= 0) {
        return;
    }
    const auto it = s->by_data.find(weight);
    if (it == s->by_data.end()) {
        return;
    }
    const int     il   = it->second.first;
    const layer & L    = s->layers[il];
    const bool    bias = !L.bias.empty();
    // models with expert groups only select from the groups with the highest sum of their two best experts
    const int n_groups = std::max(1, (int) s->model->hparams.n_expert_groups);
    const int n_in     = s->n_expert/n_groups;
    const int n_used   = std::min(n_groups, std::max(1, (int) s->model->hparams.n_group_used));
    // the router adds the bias to the probabilities or to the logits
    const bool    on_logits = s->model->hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID_LOGIT_ADD;
    std::vector<float> & prob = s->prob;
    prob.resize(s->n_expert);
    for (int e = 0; e < s->n_expert; e++) {
        prob[e] = !bias ? logits[e] : (on_logits ? logits[e] : 1.0f/(1.0f + std::exp(-logits[e]))) + L.bias[e];
    }
    float limit = -INFINITY;
    std::vector<float> & sums = s->group_sum;
    if (n_used < n_groups) {
        sums.resize(2*n_groups);
        for (int g = 0; g < n_groups; g++) {
            float a = -INFINITY;
            float b = -INFINITY;
            for (int e = g*n_in; e < (g + 1)*n_in; e++) {
                if (prob[e] > a) {
                    b = a;
                    a = prob[e];
                } else if (prob[e] > b) {
                    b = prob[e];
                }
            }
            sums[g] = sums[n_groups + g] = a + b;
        }
        std::nth_element(sums.begin(), sums.begin() + n_used - 1, sums.begin() + n_groups, std::greater<float>());
        limit = sums[n_used - 1];
    }
    // the best experts, sorted
    constexpr int max_m = 16;
    float best[max_m];
    int   id[max_m];
    int   n = 0;
    top_m = std::min(top_m, max_m);
    for (int e = 0; e < s->n_expert; e++) {
        const float p = prob[e];
        if ((n == top_m && !(p > best[n - 1])) || (n_used < n_groups && sums[n_groups + e/n_in] < limit)) {
            continue;
        }
        int k = n < top_m ? n++ : n - 1;
        for (; k > 0 && p > best[k - 1]; k--) {
            best[k] = best[k - 1];
            id[k]   = id[k - 1];
        }
        best[k] = p;
        id[k]   = e;
    }
    uint32_t todo[max_m];
    int      n_todo = 0;
    expert * row  = s->experts.data() + (size_t) il*s->n_expert;
    const uint32_t tick = s->tick.load(std::memory_order_relaxed);
    for (int k = n - 1; k >= 0; k--) {
        expert & e = row[id[k]];
        if (cold[id[k]] && !e.cached.exchange(true, std::memory_order_relaxed)) {
            e.tick.store(tick + 2, std::memory_order_relaxed); // the next layer uses it
            todo[n_todo++] = (uint32_t) ((size_t) il*s->n_expert + id[k]);
        }
    }
    if (n_todo == 0) {
        return;
    }
    s->n_cached.fetch_add(n_todo, std::memory_order_relaxed);
    s->n_predicted += n_todo;
    {
        std::lock_guard<std::mutex> lock(s->io_mutex);
        s->io_queue.insert(s->io_queue.end(), todo, todo + n_todo); // the most likely one is read first
    }
    if (n_todo > 1) {
        s->io_cv.notify_all();
    } else {
        s->io_cv.notify_one();
    }
}

static bool read_full(int fd, char * dst, size_t size, size_t need, uint64_t offset) {
    size_t done = 0;
    while (done < need) {
        const ssize_t r = pread(fd, dst + done, size - done, (off_t) (offset + done));
        if (r <= 0) {
            return false;
        }
        done += (size_t) r;
    }
    return true;
}

static int direct_fd(state & s, int fd) {
    std::lock_guard<std::mutex> lock(s.direct_mutex);
    const auto it = s.direct.find(fd);
    if (it != s.direct.end()) {
        return it->second;
    }
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    return s.direct[fd] = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
}

static void read_ahead(int fd, uint64_t begin, uint64_t end) {
    const uint64_t window = 128*1024; // the kernel reads one readahead window per call
    for (uint64_t o = begin; o < end; o += window) {
        posix_fadvise(fd, (off_t) o, (off_t) std::min(window, end - o), POSIX_FADV_WILLNEED);
    }
}

// the data of the unit starts at slot + its file offset % page size: the disk reads whole pages into place
static size_t unit_shift(const stream::unit & u, int & fd, uint64_t & offset) {
    const char * data = (const char *) u.weight->data + (size_t) u.first*u.weight->nb[2];
    int      fd1 = -1;
    uint64_t o1  = 0;
    const size_t size = u.size();
    if (!g_resolver(data, &fd, &offset) || !g_resolver(data + size - 1, &fd1, &o1) || fd1 != fd || o1 - offset != size - 1) {
        fd = -1;
        return 0;
    }
    return (size_t) (offset % page_size());
}

static void stream_read(state & s, const stream::unit & u, char * slot) {
    stream & st = s.st;
    const size_t slab = u.weight->nb[2];
    const char * data = (const char *) u.weight->data + (size_t) u.first*slab;
    int      fd = -1;
    uint64_t offset = 0;
    const size_t shift = unit_shift(u, fd, offset);
    if (fd < 0) {
        memcpy(slot, data, u.size());
        return;
    }
    const int      fd_direct = direct_fd(s, fd);
    const uint64_t mask = page_size() - 1;
    const uint64_t base = offset - shift; // file offset of the slot
    expert *       row  = s.experts.data() + (size_t) u.il*s.n_expert + u.first;
    for (int e = 0; e < u.n; e++) {
        // the cache has room: take the experts of the warm-up along
        if (row[e].warm && !row[e].cached.load(std::memory_order_relaxed) &&
                s.n_cached.load(std::memory_order_relaxed) < s.limit.load(std::memory_order_relaxed) &&
                !row[e].cached.exchange(true, std::memory_order_relaxed)) {
            s.n_cached++;
            s.n_warm++;
        }
    }
    for (int e = 0; e < u.n;) {
        const bool cached = row[e].cached.load(std::memory_order_relaxed);
        int n = 1;
        while (e + n < u.n && row[e + n].cached.load(std::memory_order_relaxed) == cached) {
            n++;
        }
        const uint64_t b = offset + (uint64_t) e*slab;
        const uint64_t t = b + (uint64_t) n*slab + (e + n == u.n ? u.pad : 0);
        bool ok = false;
        if (!cached && fd_direct >= 0) {
            const uint64_t b0 = b & ~mask;
            const uint64_t t0 = (t + mask) & ~mask;
            ok = read_full(fd_direct, slot + (b0 - base), t0 - b0, t - b0, b0);
        } else if (cached) {
            read_ahead(fd, b, t);
        }
        if (!ok && !read_full(fd, slot + (b - base), t - b, t - b, b)) {
            memcpy(slot + (b - base), data + (size_t) e*slab, t - b);
        }
        (cached ? st.b_cache : st.b_disk) += t - b;
        e += n;
    }
}

void copy(const std::vector<copy_job> & jobs) {
    state * s = g_hook_state.load(std::memory_order_acquire);
    if (!s || !s->st.budget) {
        for (const copy_job & j : jobs) {
            memcpy(j.dst, j.src, j.size);
        }
        return;
    }
    std::atomic<size_t> next{0};
    auto work = [&]() {
        std::unique_ptr<char, void (*)(void *)> bounce(nullptr, free);
        size_t cap = 0;
        const size_t page = page_size();
        for (size_t i = next++; i < jobs.size(); i = next++) {
            const copy_job & j = jobs[i];
            const uintptr_t src = (uintptr_t) j.src;
            auto it = s->by_addr.upper_bound(src);
            bool cached = true;
            if (it != s->by_addr.begin()) {
                --it;
                const ggml_tensor * w = it->second.first;
                if (src + j.size <= it->first + ggml_nbytes(w)) {
                    const expert * row = s->experts.data() + (size_t) it->second.second*s->n_expert;
                    for (size_t e = (src - it->first)/w->nb[2]; e <= (src + j.size - 1 - it->first)/w->nb[2]; e++) {
                        cached = cached && row[e].cached.load(std::memory_order_relaxed);
                    }
                }
            }
            int      fd = -1;
            uint64_t offset = 0;
            if (!cached && g_resolver(j.src, &fd, &offset)) {
                const int      fd_direct = direct_fd(*s, fd);
                const uint64_t b0   = offset & ~(uint64_t) (page - 1);
                const size_t   need = (size_t) (offset + j.size - b0);
                const size_t   size = (need + page - 1) & ~(page - 1);
                if (size > cap) {
                    bounce.reset((char *) aligned_alloc(page, size));
                    cap = bounce ? size : 0;
                }
                if (fd_direct >= 0 && bounce && read_full(fd_direct, bounce.get(), size, need, b0)) {
                    memcpy(j.dst, bounce.get() + (offset - b0), j.size);
                    continue;
                }
            }
            memcpy(j.dst, j.src, j.size);
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < std::min<size_t>(8, jobs.size()); t++) {
        threads.emplace_back(work);
    }
    work();
    for (std::thread & t : threads) {
        t.join();
    }
}

static void stream_main(state & s) {
    stream & st = s.st;
    std::unique_lock<std::mutex> lock(st.mutex);
    while (true) {
        st.cv_read.wait(lock, [&] {
            return st.quit || (st.active && st.n_taken < st.units.size() && st.n_taken < st.n_uploaded + st.n_slots);
        });
        if (st.quit) {
            return;
        }
        const size_t i    = st.n_taken++;
        const size_t slot = i % st.n_slots;
        const stream::unit u = st.units[i];
        const bool   wait = st.used[slot] != 0;
        st.n_reading++;
        lock.unlock();
        if (wait) {
            ggml_backend_event_synchronize(st.events[slot]);
        }
        stream_read(s, u, st.base + slot*st.slot_size);
        lock.lock();
        st.n_reading--;
        st.units[i].ready = true;
        st.cv_ready.notify_all();
    }
}

// with the mutex held and no reader at work
static void stream_free(stream & st) {
    for (size_t i = 0; i < st.events.size(); i++) {
        if (st.used[i]) {
            ggml_backend_event_synchronize(st.events[i]);
        }
        ggml_backend_event_free(st.events[i]);
    }
    st.events.clear();
    st.used.clear();
    ggml_backend_buffer_free(st.buffer);
    st.buffer  = nullptr;
    st.n_slots = 0;
}

static constexpr int    stream_unit_experts = 4;
static constexpr size_t stream_unit_pad     = 512;

// units of the used experts, counts nullptr: of all
static void stream_add(state & s, const ggml_tensor * w, int il, const int64_t * counts) {
    for (int e = 0; e < s.n_expert;) {
        if (counts && counts[e] == 0) {
            e++;
            continue;
        }
        int n = 1;
        while (n < stream_unit_experts && e + n < s.n_expert && (!counts || counts[e + n] != 0)) {
            n++;
        }
        const size_t pad = e + n < s.n_expert ? std::min(stream_unit_pad, w->nb[2]) : 0;
        s.st.units.push_back({w, il, e, n, pad, false});
        e += n;
    }
}

static ggml_backend_sched_read stream_begin(void * /*user*/, ggml_backend_dev_t dev,
        const ggml_tensor * const * weights, int n_weights, int64_t n_tokens) {
    state * s = g_hook_state.load(std::memory_order_acquire);
    if (!s || s->st.budget == 0) {
        return GGML_SCHED_READ_NONE;
    }
    stream & st = s->st;
    std::unique_lock<std::mutex> lock(st.mutex);
    if (st.active) {
        return GGML_SCHED_READ_NONE;
    }
    size_t max_slab = 0;
    for (int i = 0; i < n_weights; i++) {
        const ggml_tensor * w = weights[i];
        if (s->by_data.find(w->data) == s->by_data.end() || w->ne[2] != s->n_expert || w->ne[3] != 1) {
            return GGML_SCHED_READ_NONE;
        }
        max_slab = std::max(max_slab, w->nb[2]);
    }

    const size_t page      = page_size();
    const size_t slot_size = ((stream_unit_experts*max_slab + stream_unit_pad + page - 1)/page + 1)*page;
    if (st.buffer && st.slot_size < slot_size) {
        stream_free(st);
    }
    if (!st.buffer) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        const size_t n_slots = std::max<size_t>(4, st.budget/slot_size);
        st.buffer = buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + page) : nullptr;
        if (!st.buffer) {
            fprintf(stderr, "expert_pages: no pinned RAM for the read stream (%zu MiB)\n", (n_slots*slot_size) >> 20);
            return GGML_SCHED_READ_NONE;
        }
        st.base      = (char *) (((uintptr_t) ggml_backend_buffer_get_base(st.buffer) + page - 1) & ~(uintptr_t) (page - 1));
        st.slot_size = slot_size;
        st.n_slots   = n_slots;
        st.used.assign(n_slots, 0);
        for (size_t i = 0; i < n_slots; i++) {
            st.events.push_back(ggml_backend_event_new(dev));
        }
    }
    while ((int) st.threads.size() < st.n_threads) {
        st.threads.emplace_back([s]() { stream_main(*s); });
    }
    // the slots of the last graph may still upload: their events stay valid, the units start at slot 0 again
    const bool all = n_tokens >= st.all_tokens;
    st.weights.assign(weights, weights + n_weights);
    st.units.clear();
    st.range.assign(n_weights, {1, 0});
    if (all) {
        for (int i = 0; i < n_weights; i++) {
            st.range[i].first = st.units.size();
            stream_add(*s, weights[i], s->by_data.at(weights[i]->data).first, nullptr);
            st.range[i].second = st.units.size();
        }
    }
    st.n_taken    = 0;
    st.n_uploaded = 0;
    st.n_tokens   = n_tokens;
    st.active     = true;
    st.n_graphs++;
    st.cv_read.notify_all();
    return all ? GGML_SCHED_READ_ALL : GGML_SCHED_READ_USED;
}

// the selection of a layer is known: read its experts for all weights
static void stream_select(state & s, int index, const int32_t * ids, int64_t n_ids) {
    stream & st = s.st;
    const int il = s.by_data.at(st.weights[index]->data).first;
    st.counts.assign(s.n_expert, 0);
    for (int64_t i = 0; i < n_ids; i++) {
        st.counts[ids[i]]++;
    }
    score_use(&s, il, st.counts.data(), st.n_tokens, true);
    // what the answer likely needs enters the page cache, the rest passes it by
    const double gain  = s.gain.load(std::memory_order_relaxed);
    const double level = s.level.load(std::memory_order_relaxed);
    expert * row = s.experts.data() + (size_t) il*s.n_expert;
    for (int e = 0; e < s.n_expert; e++) {
        if (st.counts[e] != 0 && !row[e].cached.load(std::memory_order_relaxed) &&
                (s.n_cached.load(std::memory_order_relaxed) < s.limit.load(std::memory_order_relaxed) ||
                 row[e].score.load(std::memory_order_relaxed)/gain + row[e].prior > level) &&
                !row[e].cached.exchange(true, std::memory_order_relaxed)) {
            s.n_cached++;
        }
    }
    for (int i = index; i < (int) st.weights.size() && s.by_data.at(st.weights[i]->data).first == il; i++) {
        st.range[i].first = st.units.size();
        stream_add(s, st.weights[i], il, st.counts.data());
        st.range[i].second = st.units.size();
    }
    st.cv_read.notify_all();
}

static bool stream_upload(void * /*user*/, ggml_backend_t backend, int index, ggml_tensor * dst,
        const int32_t * ids, int64_t n_ids) {
    state &  s  = *g_state;
    stream & st = s.st;
    std::unique_lock<std::mutex> lock(st.mutex);
    if (!st.active) {
        return false;
    }
    s.t_batch.store(time_ms(), std::memory_order_relaxed); // the warm-up waits
    if (st.range[index].first > st.range[index].second) {
        stream_select(s, index, ids, n_ids);
    }
    const size_t begin = st.range[index].first;
    const size_t end   = st.range[index].second;
    for (size_t i = st.n_uploaded; i < end; i++) {
        if (!st.units[i].ready) {
            const auto t0 = std::chrono::steady_clock::now();
            st.cv_ready.wait(lock, [&] { return st.units[i].ready; });
            st.wait_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        }
        if (i >= begin) { // the scheduler copied the weights before it another way
            const stream::unit & u = st.units[i];
            const size_t slot = i % st.n_slots;
            int      fd = -1;
            uint64_t offset = 0;
            const size_t shift = unit_shift(u, fd, offset);
            ggml_backend_tensor_set_async(backend, dst, st.base + slot*st.slot_size + shift,
                    (size_t) u.first*u.weight->nb[2], u.size());
            ggml_backend_event_record(st.events[slot], backend);
            st.used[slot] = 1;
        }
        st.n_uploaded = i + 1;
        st.cv_read.notify_one();
    }
    return true;
}

static void stream_end(void * /*user*/) {
    stream & st = g_state->st;
    std::unique_lock<std::mutex> lock(st.mutex);
    st.active = false;
    st.cv_ready.wait(lock, [&] { return st.n_reading == 0; });
    st.units.clear();
    st.t_end = time_ms();
}

void attach_reader(ggml_backend_sched_t sched) {
    // the context exists before the tier: stream_begin() checks the state
    if (!requested()) {
        return;
    }
    const ggml_backend_sched_weight_reader reader = { stream_begin, stream_upload, stream_end, nullptr };
    ggml_backend_sched_set_weight_reader(sched, &reader);
}

static void helper_main(state & s) {
    drop_join(); // the warm-up needs the room
    drop_device_weights(s);

    std::vector<uint32_t> warm;
    if (s.warm > 0) {
        for (size_t i = 0; i < s.experts.size(); i++) {
            const layer & L = s.layers[i/s.n_expert];
            if (s.experts[i].prior > 0.0f && (L.on_device.empty() || !L.on_device[i % s.n_expert])) {
                warm.push_back((uint32_t) i);
            }
        }
        std::stable_sort(warm.begin(), warm.end(), [&](uint32_t a, uint32_t b) { return s.experts[a].prior > s.experts[b].prior; });
        warm.resize(std::min<size_t>(warm.size(), (size_t) (s.warm/(double) s.bytes)));
        std::lock_guard<std::mutex> lock(s.st.mutex);
        for (const uint32_t i : warm) {
            s.experts[i].warm = true;
        }
    }

    std::vector<std::pair<double, uint32_t>> cands;
    auto   t_limit = std::chrono::steady_clock::time_point{};
    size_t next    = 0;
    size_t cursor  = 0;
    while (!s.quit.load(std::memory_order_relaxed)) {
        const auto now = std::chrono::steady_clock::now();
        if (now - t_limit > std::chrono::milliseconds(100)) {
            update_limit(s);
            t_limit = now;
        }
        evict_surplus(s, cands);
        const int64_t t_ms = time_ms();
        // a prompt reads at the full speed of the disk itself, and decode reads must not queue behind the warm-up
        const bool    hold = t_ms - s.t_batch.load(std::memory_order_relaxed) < 300;
        const bool    slow = t_ms - s.t_small.load(std::memory_order_relaxed) < 300;
        if (next < warm.size() && !hold) {
            if (slow) {
                std::this_thread::sleep_for(std::chrono::microseconds(1500));
            }
            for (int k = 0; k < (slow ? 1 : 8) && next < warm.size(); k++, next++) {
                if (s.n_cached.load(std::memory_order_relaxed) >= s.limit.load(std::memory_order_relaxed)) {
                    next = warm.size();
                    break;
                }
                expert & e = s.experts[warm[next]];
                if (!e.cached.exchange(true, std::memory_order_relaxed)) {
                    s.n_cached++;
                    s.n_warm++;
                    warm_expert(s, warm[next]);
                }
            }
            continue;
        }
        if (s.n_cached.load(std::memory_order_relaxed) > s.limit.load(std::memory_order_relaxed)) {
            continue;
        }
        if (s.st.budget > 0) {
            std::unique_lock<std::mutex> lock(s.st.mutex, std::try_to_lock);
            if (lock && s.st.buffer && !s.st.active && time_ms() - s.st.t_end > 1000) {
                stream_free(s.st); // the answer runs: its experts need the RAM
            }
        }
        check_reclaimed(s, cursor, 64);
        std::unique_lock<std::mutex> lock(s.mutex);
        s.cv.wait_for(lock, std::chrono::milliseconds(50), [&] {
            return s.quit.load(std::memory_order_relaxed) ||
                    s.n_cached.load(std::memory_order_relaxed) > s.limit.load(std::memory_order_relaxed);
        });
    }
}

void init(const llama_model & model, std::vector<layer> && layers) {
    if (g_state || !requested()) {
        return;
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = cpu ? ggml_backend_dev_backend_reg(cpu) : nullptr;
    using use_hook_fn     = void (*)(const void *, const int64_t *, int, int64_t, bool);
    using set_use_hook_fn = void (*)(use_hook_fn);
    set_use_hook_fn set_use_hook = reg ? (set_use_hook_fn) ggml_backend_reg_get_proc_address(reg, "ggml_set_moe_use_hook") : nullptr;
    g_slab_evicted = reg ? (void (*)(const void *)) ggml_backend_reg_get_proc_address(reg, "ggml_moe_slab_evicted") : nullptr;
    using get_resolver_fn = resolver_fn (*)();
    get_resolver_fn get_resolver = reg ? (get_resolver_fn) ggml_backend_reg_get_proc_address(reg, "ggml_get_moe_file_resolver") : nullptr;
    g_resolver = get_resolver ? get_resolver() : nullptr;
    if (!set_use_hook || !g_resolver || layers.empty()) {
        fprintf(stderr, "expert_pages: needs cold experts on the CPU and LLAMA_EXPERT_FADVISE=1; off\n");
        return;
    }

    auto s = std::make_unique<state>();
    s->model    = &model;
    s->decay    = env_number("LLAMA_EXPERT_PAGES_DECAY", 0.99, 0.5, 0.9999);
    s->keep_free  = env_number("LLAMA_EXPERT_PAGES_FREE_MIB",  1536, 0, 1 << 20)*(1 << 20);
    s->keep_other = env_number("LLAMA_EXPERT_PAGES_OTHER_MIB", 2048, 0, 1 << 20)*(1 << 20);
    s->warm     = env_number("LLAMA_EXPERT_PAGES_WARM_GIB", 0, 0, 1024)*(1 << 30);
    s->st.budget    = (size_t) env_number("LLAMA_EXPERT_PAGES_STREAM_MIB", 0, 0, 1 << 20)*(1 << 20);
    s->st.n_threads = (int) env_number("LLAMA_EXPERT_PAGES_STREAM_THREADS", 4, 1, 64);
    s->st.all_tokens = (int64_t) env_number("LLAMA_EXPERT_PAGES_STREAM_ALL_TOKENS", 1024, 0, 1 << 30);
    const double prior = env_number("LLAMA_EXPERT_PAGES_PRIOR", 0.3, 0, 100);
    s->n_expert = (int) layers[0].heat.size();
    for (size_t il = 0; il < layers.size(); il++) {
        size_t bytes = 0;
        for (size_t k = 0; k < layers[il].weights.size(); k++) {
            const ggml_tensor * w = layers[il].weights[k];
            int fd = -1;
            uint64_t offset = 0;
            if ((int) w->ne[2] != s->n_expert || !g_resolver(w->data, &fd, &offset)) {
                fprintf(stderr, "expert_pages: %s is not mapped from a file or has another number of experts; off\n", w->name);
                return;
            }
            s->by_data[w->data] = {(int) il, (int) k};
            s->by_addr[(uintptr_t) w->data] = {w, (int) il};
            bytes += w->nb[2];
        }
        s->bytes = std::max(s->bytes, bytes);
    }
    s->layers  = std::move(layers);
    s->experts = std::vector<expert>(s->layers.size()*(size_t) s->n_expert);
    for (size_t il = 0; il < s->layers.size(); il++) {
        double sum = 0;
        for (float h : s->layers[il].heat) {
            sum += h;
        }
        // uses per token at a steady rate settle at rate/(1 - decay); every token selects n_expert_used experts
        for (int e = 0; e < s->n_expert && sum > 0; e++) {
            s->experts[il*s->n_expert + e].prior =
                    (float) (prior*s->layers[il].heat[e]/sum*(double) model.hparams.n_expert_used/(1.0 - s->decay));
        }
    }
    g_state = std::move(s);
    update_limit(*g_state);
    fprintf(stderr, "expert_pages: %zu layers x %d experts of %.2f MiB, room for %lld (%.1f GiB), decay %.4f, prior %.2f, warm %.1f GiB\n",
            g_state->layers.size(), g_state->n_expert, (double) g_state->bytes/(1 << 20), (long long) g_state->limit.load(),
            (double) g_state->limit.load()*(double) g_state->bytes/(1ull << 30), g_state->decay, prior, g_state->warm/(1ull << 30));
    g_hook_state.store(g_state.get(), std::memory_order_release);
    set_use_hook(on_use);
    g_state->helper = std::thread([]() { helper_main(*g_state); });
    const int n_io = (int) env_number("LLAMA_EXPERT_PAGES_IO_THREADS", 2, 1, 16);
    for (int i = 0; i < n_io; i++) {
        g_state->io_threads.emplace_back([]() { io_main(*g_state); });
    }
    static bool registered = false;
    if (!registered) {
        registered = true;
        atexit([]() { stop(nullptr); });
    }
}

void stop(const llama_model * model) {
    if (!g_state || (model && g_state->model != model)) {
        return;
    }
    g_drop_quit = true;
    g_hook_state.store(nullptr, std::memory_order_release);
    g_state->quit = true;
    g_state->cv.notify_all();
    {
        std::lock_guard<std::mutex> lock(g_state->io_mutex);
        g_state->io_cv.notify_all();
    }
    for (std::thread & t : g_state->io_threads) {
        t.join();
    }
    if (g_state->helper.joinable()) {
        g_state->helper.join();
    }
    {
        stream & st = g_state->st;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            st.quit = true;
            st.cv_read.notify_all();
        }
        for (std::thread & t : st.threads) {
            t.join();
        }
        if (st.buffer) {
            stream_free(st);
        }
        for (const auto & it : g_state->direct) {
            if (it.second >= 0) {
                close(it.second);
            }
        }
        if (st.n_graphs > 0) {
            fprintf(stderr, "expert_pages: %llu prompt batches read %.1f GiB from the page cache and %.1f GiB from the disk, uploads waited %.1f s\n",
                    (unsigned long long) st.n_graphs, (double) st.b_cache.load()/(1ull << 30), (double) st.b_disk.load()/(1ull << 30),
                    (double) st.wait_us/1e6);
        }
    }
    const state & s = *g_state;
    fprintf(stderr, "expert_pages: %lld of %lld experts cached, %llu evicted in %.1f s, %llu reclaimed by the kernel, %llu warmed up, %llu predicted\n",
            (long long) s.n_cached.load(), (long long) s.limit.load(), (unsigned long long) s.n_evicted.load(),
            (double) s.evict_us.load()/1e6, (unsigned long long) s.n_lost.load(), (unsigned long long) s.n_warm.load(), (unsigned long long) s.n_predicted.load());
    g_state.reset();
}

#else

void drop_other_files(const std::vector<int> &) {}
void init(const llama_model &, std::vector<layer> &&) {}
bool active() { return false; }
void prefetch(const void *, const float *, const int32_t *, int) {}
void attach_reader(ggml_backend_sched_t) {}
void copy(const std::vector<copy_job> & jobs) {
    for (const copy_job & j : jobs) {
        memcpy(j.dst, j.src, j.size);
    }
}
void stop(const llama_model *) {}

#endif

}
