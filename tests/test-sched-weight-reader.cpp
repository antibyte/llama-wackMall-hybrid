// ggml_backend_sched_set_weight_reader: a MUL_MAT_ID with weights in host memory gives the same result whether the
// scheduler copies the weights itself, a reader uploads all experts, or a reader uploads only the selected ones

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static constexpr int64_t n_in = 64, n_out = 32, n_expert = 16, n_used = 2, n_tokens = 64;

struct reader_state {
    ggml_backend_sched_read mode = GGML_SCHED_READ_NONE;
    std::vector<char> data; // must stay valid until the graph is done
    int n_begin = 0, n_upload = 0, n_end = 0;
    int64_t n_tokens = 0;
};

static ggml_backend_sched_read reader_begin(void * user, ggml_backend_dev_t dev, const ggml_tensor * const * weights,
        int n_weights, int64_t batch) {
    auto & s = *(reader_state *) user;
    GGML_ASSERT(dev && n_weights == 1 && weights[0]->ne[2] == n_expert);
    s.n_begin++;
    s.n_tokens = batch;
    return s.mode;
}

static bool reader_upload(void * user, ggml_backend_t backend, int index, ggml_tensor * dst, const int32_t * ids, int64_t n_ids) {
    auto & s = *(reader_state *) user;
    GGML_ASSERT(index == 0 && (ids != nullptr) == (s.mode == GGML_SCHED_READ_USED));
    s.n_upload++;
    if (ids) {
        // experts that the batch does not select must not matter
        GGML_ASSERT(n_ids == n_used*n_tokens);
        std::vector<bool> used(n_expert, false);
        for (int64_t i = 0; i < n_ids; i++) {
            used[ids[i]] = true;
        }
        const size_t n = dst->nb[2]/sizeof(float);
        for (int64_t e = 0; e < n_expert; e++) {
            if (!used[e]) {
                std::fill_n((float *) s.data.data() + e*n, n, std::numeric_limits<float>::quiet_NaN());
            }
        }
    }
    ggml_backend_tensor_set_async(backend, dst, s.data.data(), 0, s.data.size());
    return true;
}

static void reader_end(void * user) {
    ((reader_state *) user)->n_end++;
}

static std::vector<float> run(ggml_backend_t gpu, ggml_backend_t cpu, reader_state * state) {
    ggml_init_params params = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(params);
    ggml_context * ctx   = ggml_init(params);

    ggml_tensor * w = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, n_in, n_out, n_expert);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, cpu);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> data(ggml_nelements(w));
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = std::sin(0.37f*(float) i);
    }
    ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));

    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 1, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_set_input(x);
    ggml_set_input(ids);
    ggml_tensor * out = ggml_mul_mat_id(ctx, w, ggml_scale(ctx, x, 2.0f), ids);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backends[] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (state) {
        state->data.resize(ggml_nbytes(w));
        memcpy(state->data.data(), data.data(), state->data.size());
        const ggml_backend_sched_weight_reader reader = { reader_begin, reader_upload, reader_end, state };
        ggml_backend_sched_set_weight_reader(sched, &reader);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));

    std::vector<float>   vx(ggml_nelements(x));
    std::vector<int32_t> vi(ggml_nelements(ids));
    for (size_t i = 0; i < vx.size(); i++) {
        vx[i] = std::cos(0.11f*(float) i);
    }
    for (int64_t t = 0; t < n_tokens; t++) {
        vi[2*t + 0] = (int32_t) (3*(t % 4));     // 0, 3, 6, 9
        vi[2*t + 1] = (int32_t) (3*(t % 4) + 1); // 1, 4, 7, 10
    }
    ggml_backend_tensor_set(x, vx.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, vi.data(), 0, ggml_nbytes(ids));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    return res;
}

int main() {
#ifdef _WIN32
    _putenv_s("GGML_SCHED_PREFETCH_EXPERTS", "2");
#else
    setenv("GGML_SCHED_PREFETCH_EXPERTS", "2", 1);
#endif
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !dev; i++) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_dev_get(i), &props);
        if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU && props.caps.async && props.caps.events) {
            dev = ggml_backend_dev_get(i);
        }
    }
    if (!dev) {
        printf("no GPU with async copies and events, skipped\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    const std::vector<float> expected = run(gpu, cpu, nullptr);
    for (const float v : expected) {
        GGML_ASSERT(std::isfinite(v));
    }
    for (const ggml_backend_sched_read mode : { GGML_SCHED_READ_NONE, GGML_SCHED_READ_ALL, GGML_SCHED_READ_USED }) {
        reader_state state;
        state.mode = mode;
        const std::vector<float> got = run(gpu, cpu, &state);
        const int n = mode == GGML_SCHED_READ_NONE ? 0 : 1;
        GGML_ASSERT(state.n_begin == 1 && state.n_tokens == n_tokens && state.n_upload == n && state.n_end == n);
        GGML_ASSERT(memcmp(got.data(), expected.data(), got.size()*sizeof(float)) == 0);
        printf("%s: mode %d ok\n", ggml_backend_dev_name(dev), (int) mode);
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
