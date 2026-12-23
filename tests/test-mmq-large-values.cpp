// The CUDA matrix kernels keep scales and sums of the right side as 16 bit floats.
// Large inputs must not overflow them (they did above a sum of 65504, the results were NaN).

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> mul_mat(ggml_backend_t backend, ggml_type type, const std::vector<char> & w, const std::vector<float> & y, int n, int m, int k) {
    ggml_context * ctx = ggml_init({ 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_tensor  * a   = ggml_new_tensor_2d(ctx, type, n, m);
    ggml_tensor  * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, k);
    ggml_tensor  * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph  * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(a, w.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, y.data(), 0, ggml_nbytes(b));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_load_all();
    const int n = 512;
    const int m = 128;
    const int k = 64;
    const ggml_type types[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ4_XS,
    };
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> w(n*m);
    for (float & v : w) {
        v = 0.05f*normal(rng) + 0.02f;
    }
    const std::vector<float> imatrix(n, 1.0f);

    int n_tested = 0;
    int n_failed = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            printf("%s: no backend, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }
        n_tested++;
        for (const ggml_type type : types) {
            std::vector<char> wq(ggml_row_size(type, n)*m);
            ggml_quantize_chunk(type, w.data(), wq.data(), 0, m, n, imatrix.data());
            std::vector<float> wd(n*m);
            ggml_get_type_traits(type)->to_float(wq.data(), wd.data(), n*m);

            for (const float large : { 1.0f, 2000.0f, 2100.0f, 60000.0f, 3e6f }) {
                // one row per position of the large values in a block of 128, every other row stays small
                std::vector<float> y(n*k);
                for (float & v : y) {
                    v = normal(rng);
                }
                for (int row = 0; row < 8; row++) {
                    for (int j = 0; j < 32; j++) {
                        y[(4*row + 1)*n + 128 + 16*row + j] = row % 2 ? large : -large;
                    }
                }
                const std::vector<float> res = mul_mat(backend, type, wq, y, n, m, k);
                double worst = 0.0;
                for (int row = 0; row < k; row++) {
                    double err = 0.0;
                    double ref = 0.0;
                    for (int r = 0; r < m; r++) {
                        double sum = 0.0;
                        for (int j = 0; j < n; j++) {
                            sum += (double) wd[r*n + j]*y[row*n + j];
                        }
                        err += (res[row*m + r] - sum)*(res[row*m + r] - sum);
                        ref += sum*sum;
                    }
                    const double nmse = err/ref;
                    worst = std::isfinite(nmse) ? std::fmax(worst, nmse) : INFINITY;
                    if (!std::isfinite(nmse)) {
                        break;
                    }
                }
                const bool ok = worst < 1e-2;
                n_failed += !ok;
                printf("%s %-6s values up to %8.0f: nmse %.1e %s\n", ggml_backend_dev_name(dev), ggml_type_name(type), large, worst, ok ? "ok" : "FAILED");
            }
        }
        ggml_backend_free(backend);
    }
    if (n_tested == 0) {
        printf("no CUDA device, skipped\n");
    }
    return n_failed ? 1 : 0;
}
