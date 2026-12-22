// GGML_SCHED_QUEUE_AHEAD lets a device stream wait for the host. Another thread that frees device or pinned memory
// meanwhile must not keep the host from its next driver calls (it did: both sides waited forever).

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main() {
    ggml_backend_load_all();
    int n_tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const auto * iface = (const ggml_backend_queue_ahead_i *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_queue_ahead");
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        if (!iface || !host) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            printf("%s: no backend, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead(), nullptr, true });
        ggml_tensor  * t   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << 20);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
        std::vector<float> data(ggml_nelements(t), 1.0f);

        std::atomic<bool> quit{false};
        std::atomic<int>  n_iter{0};
        std::atomic<int>  n_freed{0};
        std::thread other([&]() {
            for (int k = 0; !quit; k++) {
                ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(k % 2 ? host : ggml_backend_dev_buffer_type(dev), 16 << 20);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ggml_backend_buffer_free(b);
                n_freed++;
            }
        });
        std::thread watchdog([&]() {
            for (int last = -1; !quit;) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                static int idle = 0;
                idle = n_iter == last ? idle + 1 : 0;
                last = n_iter;
                if (idle == 10) {
                    printf("deadlock after %d iterations\n", last);
                    fflush(stdout);
                    _Exit(1);
                }
            }
        });

        ggml_backend_event_t event = ggml_backend_event_new(dev);
        const auto t0 = std::chrono::steady_clock::now();
        bool supported = true;
        while (supported && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(4)) {
            ggml_backend_event_record(event, backend);
            const uint32_t ticket = iface->flag_wait(backend);
            supported = ticket != 0;
            for (int k = 0; k < 4; k++) {
                ggml_backend_tensor_set_async(backend, t, data.data(), 0, ggml_nbytes(t)/64);
            }
            ggml_backend_event_synchronize(event);
            std::this_thread::sleep_for(std::chrono::microseconds(100)); // the host split
            if (supported) {
                iface->flag_set(backend, ticket);
            }
            n_iter++;
        }
        quit = true;
        other.join();
        watchdog.join();
        printf("%s: %d waits, %d buffers freed by another thread%s\n", ggml_backend_dev_name(dev), n_iter.load(), n_freed.load(),
                supported ? "" : " (the device cannot wait for the host)");
        n_tested++;
        ggml_backend_event_free(event);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
    printf("%d device(s) tested\n", n_tested);
    return 0;
}
