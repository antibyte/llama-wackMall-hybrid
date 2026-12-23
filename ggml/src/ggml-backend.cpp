// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));
        return size;
    }
    return ggml_nbytes(tensor);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

#ifndef GGML_SCHED_MAX_PREFETCH_SLOTS
#define GGML_SCHED_MAX_PREFETCH_SLOTS 8
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor * inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_inputs;
    // graph view of this split
    struct ggml_cgraph graph;
};

// upper bound of kept plans; the caller limits them further by forgetting graphs it drops
// (llama_context: LLAMA_GRAPH_SMALL_SHAPES)
#ifndef GGML_SCHED_MAX_PLANS
#define GGML_SCHED_MAX_PLANS 32
#endif

// the per-graph state of the scheduler (split, input copies, allocation) kept for a later run of the same
// graph object (ggml_backend_sched_plan_*); swapped with the scheduler's own fields
struct ggml_backend_sched_plan {
    const struct ggml_cgraph * key = nullptr; // null: free
    int      key_n_nodes = 0;
    uint64_t gen         = 0;                 // allocator generation when the graph was allocated
    uint64_t used        = 0;
    bool     arrays      = false;             // the arrays below exist

    bool is_reset = false;
    bool is_alloc = false;
    struct ggml_hash_set  hash_set = {};
    int                 * hv_tensor_backend_ids = nullptr;
    struct ggml_tensor ** hv_tensor_copies      = nullptr;
    int * node_backend_ids      = nullptr;
    int * leaf_backend_ids      = nullptr;
    int * prev_node_backend_ids = nullptr;
    int * prev_leaf_backend_ids = nullptr;
    struct ggml_cgraph graph = {};
    struct ggml_backend_sched_split * splits = nullptr;
    int n_splits        = 0;
    int splits_capacity = 0;
    struct ggml_tensor * graph_inputs[GGML_SCHED_MAX_SPLIT_INPUTS] = {};
    int n_graph_inputs = 0;
    struct ggml_context * ctx = nullptr;
    char * context_buffer     = nullptr;
};

static void ggml_backend_sched_plan_free(ggml_backend_sched_plan * p);

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor * graph_inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_graph_inputs;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    // GGML_SCHED_PREFETCH_EXPERTS: full-tensor H2D of offloaded MUL_MAT_ID
    // weights on a second stream so large-batch prefill copies overlap compute.
    bool prefetch_experts;
    ggml_backend_t prefetch_backend;
    int prefetch_n_slots;
    ggml_backend_buffer_t prefetch_slots[GGML_SCHED_MAX_PREFETCH_SLOTS];
    void * prefetch_base[GGML_SCHED_MAX_PREFETCH_SLOTS];
    size_t prefetch_size[GGML_SCHED_MAX_PREFETCH_SLOTS];
    bool   prefetch_borrowed[GGML_SCHED_MAX_PREFETCH_SLOTS]; // region of a provider buffer, see set_prefetch_provider
    bool   prefetch_written[GGML_SCHED_MAX_PREFETCH_SLOTS];  // a copy landed in the borrowed region
    ggml_backend_sched_prefetch_get_t prefetch_get;
    ggml_backend_sched_prefetch_put_t prefetch_put;
    void * prefetch_provider_user;
    struct ggml_backend_sched_weight_reader weight_reader; // see set_weight_reader
    bool prefetch_borrow_only; // see set_prefetch_borrow_only
    ggml_backend_event_t prefetch_ready[GGML_SCHED_MAX_PREFETCH_SLOTS];
    ggml_backend_event_t prefetch_free[GGML_SCHED_MAX_PREFETCH_SLOTS];
    bool prefetch_used[GGML_SCHED_MAX_PREFETCH_SLOTS];
    int prefetch_cur;

    ggml_backend_event_t queue_event; // GGML_SCHED_QUEUE_AHEAD: the readbacks of a host split
    ggml_backend_dev_t   queue_event_dev;

    int debug;

    // used for debugging graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;

    // kept plans (ggml_backend_sched_plan_*); plan_key is the graph the current state belongs to once
    // plan_set marked it, with its node count and the allocator generation at that time
    size_t graph_size;
    struct ggml_backend_sched_plan * plans[GGML_SCHED_MAX_PLANS];
    int n_plans;
    const struct ggml_cgraph * plan_key;
    int      plan_key_n_nodes;
    uint64_t plan_gen;
    uint64_t plan_clock;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

static void ggml_backend_sched_prefetch_bind_copies(ggml_backend_sched_t sched);

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                    // check if the split has too many inputs
                    // FIXME: count the number of inputs instead of only checking when full
                    if (split->n_inputs == GGML_SCHED_MAX_SPLIT_INPUTS) {
                        const size_t id = hash_id(src);
                        int src_backend_id = sched->hv_tensor_backend_ids[id];
                        bool supported = ggml_backend_sched_buffer_supported(sched, src, cur_backend_id);
                        if (src_backend_id != cur_backend_id && tensor_id_copy(id, cur_backend_id, 0) == NULL && !supported) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src->flags & GGML_TENSOR_FLAG_INPUT && sched->n_copies > 1) {
                    if (tensor_id_copy(src_id, src_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[src_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy;
                            if (c == sched->cur_copy) {
                                tensor_copy = src; // use the original tensor as the current copy
                            } else {
                                tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            ggml_set_input(tensor_copy);
                            ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            tensor_id_copy(src_id, src_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_graph_inputs = sched->n_graph_inputs++;
                        GGML_ASSERT(n_graph_inputs < GGML_SCHED_MAX_SPLIT_INPUTS);
                        sched->graph_inputs[n_graph_inputs] = src;
                    }
                }

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        GGML_ASSERT(n_inputs < GGML_SCHED_MAX_SPLIT_INPUTS);
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + sched->n_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sched->n_copies;

    // remember the actual graph_size for performing reallocation checks later [GGML_SCHED_DEBUG_REALLOC]
    sched->debug_prev_graph_size = sched->debug_graph_size;
    sched->debug_graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        // Optimize this split of the graph. This needs to happen before we make graph_copy,
        // so they are in sync.
        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph);

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];
        }
    }

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }

    ggml_backend_sched_prefetch_bind_copies(sched);
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && sched->debug_prev_graph_size == sched->debug_graph_size;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->debug_graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        // A failed reserve (OOM) leaves a buffer unallocated: report it instead
        // of placing tensors at NULL.
        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids) ||
                !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

// the backends must be idle: a borrowed region goes back to its owner, an own buffer is freed
static void ggml_backend_sched_prefetch_slot_free(ggml_backend_sched_t sched, int i) {
    if (sched->prefetch_slots[i] != NULL) {
        if (sched->prefetch_borrowed[i]) {
            sched->prefetch_put(sched->prefetch_provider_user, i, sched->prefetch_written[i]);
        } else {
            ggml_backend_buffer_free(sched->prefetch_slots[i]);
        }
    }
    sched->prefetch_slots[i]    = NULL;
    sched->prefetch_base[i]     = NULL;
    sched->prefetch_size[i]     = 0;
    sched->prefetch_borrowed[i] = false;
    sched->prefetch_written[i]  = false;
    sched->prefetch_used[i]     = false;
}

static void ggml_backend_sched_prefetch_disable(ggml_backend_sched_t sched, ggml_backend_t split_backend) {
    sched->prefetch_experts = false;
    if (sched->prefetch_backend) {
        ggml_backend_synchronize(split_backend);
        ggml_backend_synchronize(sched->prefetch_backend);
    }
    for (int i = 0; i < sched->prefetch_n_slots; i++) {
        ggml_backend_sched_prefetch_slot_free(sched, i);
    }
}

static bool ggml_backend_sched_is_host_moe_weight(const ggml_tensor * input, const ggml_tensor * node) {
    return input && node && input->buffer &&
        node->op == GGML_OP_MUL_MAT_ID &&
        ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(input->buffer);
}

static bool ggml_backend_sched_prefetch_eligible(const ggml_tensor * input, const ggml_tensor * node) {
    if (!ggml_backend_sched_is_host_moe_weight(input, node)) {
        return false;
    }

    // GGML_SCHED_PREFETCH_MIN_IDS: routed selections per expert from which a weight is prefetched (default 4:
    // ~128 tokens at top-k 8 of 256; Inkling sets 32 so batches up to 511 tokens keep the expert tier's stores)
    static const int64_t min_ids = [] {
        const char * env = getenv("GGML_SCHED_PREFETCH_MIN_IDS");
        const long v = env ? atol(env) : 4;
        return (int64_t) (v > 0 ? v : 4);
    }();
    const ggml_tensor * ids = node->src[2];
    return ids && ids->ne[0]*ids->ne[1] >= min_ids*input->ne[2];
}

// Device kernels read the last row of a quantized matrix up to a padded width. The buffer type adds that padding to the
// allocation size, and it has to be zero: old data of a slot behind the weight can decode to NaN.
static size_t ggml_backend_sched_padded_size(ggml_backend_t backend, const ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), tensor);
}

// queued on the stream of the backend, behind the upload of the weight
static void ggml_backend_sched_clear_padding(ggml_backend_t backend, const ggml_tensor * tensor, size_t padded_size) {
    static const char zeros[4096] = {};
    const size_t n_bytes = ggml_nbytes(tensor);
    for (size_t offs = n_bytes; offs < padded_size; ) {
        const size_t n = std::min(sizeof(zeros), padded_size - offs);
        ggml_tensor pad = {};
        pad.type   = GGML_TYPE_I8;
        pad.buffer = tensor->buffer;
        pad.data   = (char *) tensor->data + offs;
        pad.ne[0]  = (int64_t) n;
        pad.ne[1]  = pad.ne[2] = pad.ne[3] = 1;
        pad.nb[0]  = 1;
        pad.nb[1]  = pad.nb[2] = pad.nb[3] = n;
        ggml_backend_tensor_set_async(backend, &pad, zeros, 0, n);
        offs += n;
    }
}

static size_t ggml_backend_sched_prefetch_max_size(ggml_backend_sched_t sched) {
    size_t max_size = 0;
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        if (split->graph.n_nodes == 0 || split->graph.nodes[0]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            const ggml_tensor * input = split->inputs[input_id];
            if (ggml_backend_sched_prefetch_eligible(input, split->graph.nodes[0])) {
                max_size = std::max(max_size, ggml_backend_sched_padded_size(sched->backends[split->backend_id], input));
            }
        }
    }
    return max_size;
}

static bool ggml_backend_sched_prefetch_init(
        ggml_backend_sched_t sched, ggml_backend_t split_backend, size_t size, bool slot0_only) {
    if (sched->prefetch_backend == NULL) {
        ggml_backend_dev_t dev = split_backend->device;
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events) {
            sched->prefetch_experts = false;
            return false;
        }
        sched->prefetch_backend = ggml_backend_dev_init(dev, NULL);
        if (sched->prefetch_backend == NULL) {
            sched->prefetch_experts = false;
            return false;
        }
        for (int i = 0; i < sched->prefetch_n_slots; i++) {
            sched->prefetch_ready[i] = ggml_backend_event_new(dev);
            sched->prefetch_free[i]  = ggml_backend_event_new(dev);
            if (sched->prefetch_ready[i] == NULL || sched->prefetch_free[i] == NULL) {
                sched->prefetch_experts = false;
                return false;
            }
        }
        GGML_LOG_INFO("%s: expert weight prefetch enabled (%d slots)\n", __func__, sched->prefetch_n_slots);
    }

    size = std::max(size, ggml_backend_sched_prefetch_max_size(sched));
    const int n_slots = slot0_only ? 1 : sched->prefetch_n_slots;

    int n_ready = 0;
    for (int i = 0; i < n_slots; i++) {
        if (sched->prefetch_slots[i] != NULL && sched->prefetch_size[i] >= size) {
            n_ready++;
            continue;
        }
        if (sched->prefetch_borrow_only && sched->prefetch_slots[i] != NULL) {
            // a borrowed region is never grown in place: return it and ask for a larger one
            ggml_backend_synchronize(split_backend);
            ggml_backend_synchronize(sched->prefetch_backend);
            ggml_backend_sched_prefetch_slot_free(sched, i);
        }
        // borrowed memory first: it costs no free VRAM
        ggml_backend_buffer_t buf = NULL;
        void * base = NULL;
        if (sched->prefetch_get != NULL && sched->prefetch_slots[i] == NULL &&
                sched->prefetch_get(sched->prefetch_provider_user, i, size, &buf, &base)) {
            sched->prefetch_slots[i]    = buf;
            sched->prefetch_base[i]     = base;
            sched->prefetch_size[i]     = size;
            sched->prefetch_borrowed[i] = true;
            sched->prefetch_used[i]     = false;
            n_ready++;
        }
    }
    if (n_ready == n_slots) {
        return true;
    }
    if (sched->prefetch_borrow_only) {
        // the round robin uses slots 0..n-1: count the ready prefix
        n_ready = 0;
        while (n_ready < n_slots && sched->prefetch_slots[n_ready] != NULL && sched->prefetch_size[n_ready] >= size) {
            n_ready++;
        }
        if (n_ready == 0) {
            // no region now: this split copies the usual way, later splits ask again
            return false;
        }
        if (!slot0_only && n_ready < sched->prefetch_n_slots) {
            sched->prefetch_n_slots = n_ready;
            sched->prefetch_cur = 0;
            GGML_LOG_WARN("%s: expert prefetch reduced to %d borrowed slot(s) of %zu MiB\n",
                __func__, n_ready, size / (1024 * 1024));
        }
        return true;
    }
    n_ready = 0;
    for (int i = 0; i < n_slots; i++) {
        if (sched->prefetch_slots[i] != NULL && sched->prefetch_size[i] >= size) {
            n_ready++;
        }
    }

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(split_backend->device, &free_mem, &total_mem);
    GGML_UNUSED(total_mem);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(split_backend);
    // Leave MMQ/FA scratch for the 1856-wide prefill; a 210 MiB slot that
    // fits still OOMs cuMemCreate during ggml_cuda_mul_mat_q on 6 GiB.
    // GGML_SCHED_PREFETCH_HEADROOM_MIB overrides the 256 MiB.
    static const size_t mmq_headroom = [] {
        const char * env = getenv("GGML_SCHED_PREFETCH_HEADROOM_MIB");
        const long mib = env ? atol(env) : 256;
        return (size_t) (mib > 0 ? mib : 0) * 1024 * 1024;
    }();
    for (int i = 0; i < n_slots; i++) {
        if (sched->prefetch_slots[i] != NULL && sched->prefetch_size[i] >= size) {
            continue;
        }
        if (size + mmq_headroom > free_mem) {
            break;
        }
        ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft, size);
        if (new_buf == NULL) {
            GGML_LOG_WARN("%s: expert prefetch slot %d of %zu MiB failed; keeping %d slot(s)\n",
                __func__, i, size / (1024 * 1024), n_ready);
            break;
        }
        if (sched->prefetch_slots[i] != NULL) {
            ggml_backend_synchronize(split_backend);
            ggml_backend_synchronize(sched->prefetch_backend);
            ggml_backend_sched_prefetch_slot_free(sched, i);
        }
        sched->prefetch_slots[i] = new_buf;
        sched->prefetch_base[i]  = ggml_backend_buffer_get_base(new_buf);
        sched->prefetch_size[i]  = ggml_backend_buffer_get_size(new_buf);
        sched->prefetch_used[i]  = false;
        n_ready++;
        free_mem = (free_mem > size) ? free_mem - size : 0;
    }

    if (n_ready == 0) {
        GGML_LOG_WARN("%s: expert prefetch alloc of %zu MiB failed; disabling prefetch\n",
            __func__, size / (1024 * 1024));
        ggml_backend_sched_prefetch_disable(sched, split_backend);
        return false;
    }
    if (!slot0_only && n_ready < sched->prefetch_n_slots) {
        sched->prefetch_n_slots = n_ready;
        sched->prefetch_cur = 0;
        GGML_LOG_WARN("%s: expert prefetch reduced to %d slot(s) (slot %zu MiB, free %zu MiB, headroom %zu MiB)\n",
            __func__, n_ready, size / (1024 * 1024), free_mem / (1024 * 1024), mmq_headroom / (1024 * 1024));
    }
    return true;
}

static void ggml_backend_sched_prefetch_bind_copies(ggml_backend_sched_t sched) {
    if (!sched->prefetch_experts) {
        return;
    }

    ggml_backend_t split_backend = NULL;
    for (int split_id = 0; split_id < sched->n_splits && split_backend == NULL; split_id++) {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        if (split->graph.n_nodes == 0) {
            continue;
        }
        ggml_tensor * node = split->graph.nodes[0];
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            if (ggml_backend_sched_prefetch_eligible(split->inputs[input_id], node)) {
                split_backend = sched->backends[split->backend_id];
                break;
            }
        }
    }
    if (split_backend == NULL) {
        ggml_backend_sched_prefetch_release(sched);
        return;
    }
    // GGML_SCHED_PREFETCH_BIND=1 (default 0): the copies use a borrowed slot 0 when there is one, so the compute buffer
    // does not hold a second one. Without it they keep their gallocr memory.
    static const bool bind_borrowed = getenv("GGML_SCHED_PREFETCH_BIND") != NULL && atoi(getenv("GGML_SCHED_PREFETCH_BIND")) != 0;
    if (sched->prefetch_borrow_only && (!bind_borrowed || sched->prefetch_get == NULL)) {
        return;
    }

    const size_t size = ggml_backend_sched_prefetch_max_size(sched);
    // Slot 0 replaces the gallocr copy and must be bound before graph allocation.
    // Additional pipeline slots are allocated later using post-graph free memory.
    if (size == 0 || !ggml_backend_sched_prefetch_init(sched, split_backend, size, true)) {
        return;
    }

    ggml_backend_buffer_t slot0 = sched->prefetch_slots[0];
    void * base = sched->prefetch_base[0];
    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        if (split->graph.n_nodes == 0) {
            continue;
        }
        ggml_tensor * node = split->graph.nodes[0];
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            ggml_tensor * input = split->inputs[input_id];
            if (!ggml_backend_sched_prefetch_eligible(input, node)) {
                continue;
            }
            for (int c = 0; c < sched->n_copies; c++) {
                ggml_tensor * input_cpy = tensor_copy(input, split->backend_id, c);
                if (input_cpy && input_cpy->data == NULL) {
                    input_cpy->buffer = slot0;
                    input_cpy->data = base;
                }
            }
        }
    }
}

// GGML_SCHED_VIEW_UID=1 (default 0): the parts of a split launched around its deferred inputs carry an id derived from
// the split's. Without one a backend compares every node of the part with the captured graph before each launch.
// Parts of one split with the same first node differ in their length only.
static struct ggml_cgraph ggml_backend_sched_split_view(struct ggml_cgraph * graph, int i0, int i1) {
    static const bool view_uid = getenv("GGML_SCHED_VIEW_UID") != NULL && atoi(getenv("GGML_SCHED_VIEW_UID")) != 0;
    struct ggml_cgraph gv = ggml_graph_view(graph, i0, i1);
    if (view_uid && graph->uid != 0) {
        gv.uid = (1ull << 63) | (graph->uid << 24) | (uint64_t) (i1 - i0);
    }
    return gv;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    static const bool dedup_dst_sync_requested = getenv("GGML_SCHED_DEDUP_DST_SYNC") != NULL &&
            atoi(getenv("GGML_SCHED_DEDUP_DST_SYNC")) != 0;
    const bool dedup_dst_sync = dedup_dst_sync_requested && sched->n_copies == 1;
    bool copy_slot_reusable[GGML_SCHED_MAX_BACKENDS] = {};

    auto synchronize_backend = [&](ggml_backend_t backend) {
        ggml_backend_synchronize(backend);
        if (dedup_dst_sync) {
            bool found = false;
            for (int backend_id = 0; backend_id < sched->n_backends; ++backend_id) {
                if (sched->backends[backend_id] == backend) {
                    copy_slot_reusable[backend_id] = true;
                    found = true;
                }
            }
            GGML_ASSERT(found);
        }
    };
    auto synchronize_copy_slot = [&](int backend_id, ggml_backend_t backend) {
        if (!dedup_dst_sync || !copy_slot_reusable[backend_id]) {
            synchronize_backend(backend);
        }
    };

    ggml_tensor * prev_ids_tensor = nullptr;
    std::vector<int32_t> ids;
    std::vector<ggml_bitset_t> used_ids;

    // the caller reads the expert weights of this graph ahead of their uploads
    struct weight_reader_guard {
        const struct ggml_backend_sched_weight_reader * reader = nullptr;
        std::vector<const ggml_tensor *> weights;
        int  next = 0;
        bool used = false; // GGML_SCHED_READ_USED
        ~weight_reader_guard() {
            if (reader) {
                reader->end(reader->user);
            }
        }
    } weight_reader;
    if (sched->weight_reader.begin && sched->prefetch_experts && !sched->callback_eval) {
        ggml_backend_dev_t dev = nullptr;
        int64_t n_tokens = 0;
        for (int split_id = 0; split_id < sched->n_splits; split_id++) {
            const struct ggml_backend_sched_split * split = &splits[split_id];
            const ggml_tensor * node = split->graph.n_nodes > 0 ? split->graph.nodes[0] : nullptr;
            for (int input_id = 0; node && input_id < split->n_inputs; input_id++) {
                ggml_tensor * input = split->inputs[input_id];
                if (ggml_backend_sched_prefetch_eligible(input, node) &&
                        node->src[0] == tensor_copy(input, split->backend_id, sched->cur_copy)) {
                    weight_reader.weights.push_back(input);
                    dev = ggml_backend_get_device(sched->backends[split->backend_id]);
                    n_tokens = std::max(n_tokens, node->src[2]->ne[1]);
                }
            }
        }
        const enum ggml_backend_sched_read mode = weight_reader.weights.empty() ? GGML_SCHED_READ_NONE :
            sched->weight_reader.begin(sched->weight_reader.user, dev,
                    weight_reader.weights.data(), (int) weight_reader.weights.size(), n_tokens);
        if (mode != GGML_SCHED_READ_NONE) {
            weight_reader.reader = &sched->weight_reader;
            weight_reader.used   = mode == GGML_SCHED_READ_USED;
        }
    }
    // the experts that the first node of the split selects: ids (packed) and used_ids
    auto fetch_used_ids = [&](const struct ggml_backend_sched_split * split, int split_backend_id, int input_id, int64_t n_expert) {
        ggml_tensor * ids_tensor = split->graph.nodes[0]->src[2];
        ggml_backend_t ids_backend = sched->backends[split_backend_id];

        // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
        // in that case, we use the original ids tensor
        for (int i = input_id + 1; i < split->n_inputs; i++) {
            if (ids_tensor == tensor_copy(split->inputs[i], split_backend_id, sched->cur_copy)) {
                ids_tensor = split->inputs[i];
                ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i]);
                break;
            }
        }
        if (ids_tensor == prev_ids_tensor) {
            return;
        }
        ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
        ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
        synchronize_backend(ids_backend);

        // find the used experts
        used_ids.clear();
        used_ids.resize(ggml_bitset_size(n_expert));
        int64_t n_ids = 0;
        for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                int32_t id = ids[i1 * ids_tensor->nb[1]/sizeof(int32_t) + i0 * ids_tensor->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                ggml_bitset_set(used_ids.data(), id);
                ids[n_ids++] = id;
            }
        }
        ids.resize(n_ids);

        prev_ids_tensor = ids_tensor;
    };
    auto upload_weight = [&](const struct ggml_backend_sched_split * split, int input_id, ggml_backend_t backend, ggml_tensor * dst) {
        const ggml_tensor * input = split->inputs[input_id];
        if (!weight_reader.reader) {
            return false;
        }
        int i = weight_reader.next;
        while (i < (int) weight_reader.weights.size() && weight_reader.weights[i] != input) {
            i++;
        }
        if (i == (int) weight_reader.weights.size()) {
            return false;
        }
        weight_reader.next = i + 1;
        if (weight_reader.used) {
            fetch_used_ids(split, split->backend_id, input_id, input->ne[2]);
        }
        return weight_reader.reader->upload(weight_reader.reader->user, backend, i, dst,
                weight_reader.used ? ids.data() : nullptr, weight_reader.used ? (int64_t) ids.size() : 0);
    };

    // GGML_SCHED_ASYNC_USER_INPUTS=<bytes>: user inputs up to this size are handed to the split backend, which takes
    // the data over and copies all of them at once on its compute stream in front of the split, instead of one
    // blocking copy each (0 = off).
    static const size_t async_user_inputs = [] {
        const char * env = getenv("GGML_SCHED_ASYNC_USER_INPUTS");
        return env != NULL ? (size_t) std::max(0, atoi(env)) : (size_t) 0;
    }();
    typedef bool (*set_tensor_staged_t)(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t size);
    typedef void (*flush_staged_t)(ggml_backend_t backend);
    set_tensor_staged_t set_tensor_staged[GGML_SCHED_MAX_BACKENDS] = {};
    flush_staged_t      flush_staged[GGML_SCHED_MAX_BACKENDS]      = {};
    bool                staged_known[GGML_SCHED_MAX_BACKENDS]      = {};
    bool                staged_pending[GGML_SCHED_MAX_BACKENDS]    = {};
    auto copy_user_input = [&](int backend_id, ggml_backend_t backend, struct ggml_tensor * input, struct ggml_tensor * input_cpy) {
        if (async_user_inputs > 0 && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
                ggml_nbytes(input) <= async_user_inputs) {
            if (!staged_known[backend_id]) {
                staged_known[backend_id] = true;
                ggml_backend_dev_t dev = ggml_backend_get_device(backend);
                ggml_backend_reg_t reg = dev != NULL ? ggml_backend_dev_backend_reg(dev) : NULL;
                if (reg != NULL) {
                    set_tensor_staged[backend_id] = (set_tensor_staged_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_tensor_staged");
                    flush_staged[backend_id]      = (flush_staged_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_flush_staged");
                }
            }
            if (set_tensor_staged[backend_id] != NULL && flush_staged[backend_id] != NULL &&
                    set_tensor_staged[backend_id](backend, input_cpy, input->data, ggml_nbytes(input))) {
                staged_pending[backend_id] = true;
                return;
            }
        }
        ggml_backend_tensor_copy(input, input_cpy);
    };
    // must run before anything else is queued on the backend
    auto flush_user_inputs = [&](int backend_id, ggml_backend_t backend) {
        if (staged_pending[backend_id]) {
            flush_staged[backend_id](backend);
            staged_pending[backend_id] = false;
        }
    };

    // Copy CPU-produced activations into a device split only before their
    // first consumer. The independent head of that split (e.g. hot experts)
    // is launched before the preceding CPU split runs, so both overlap.
    static const bool defer_host_inputs = getenv("GGML_SCHED_DEFER_HOST_INPUTS") != NULL &&
            atoi(getenv("GGML_SCHED_DEFER_HOST_INPUTS")) != 0;
    std::vector<std::pair<int, int>> deferred_inputs; // (first consumer node, input id)
    std::vector<std::pair<int, int>> prelaunch_inputs;
    int prelaunched_split = -1;

    // returns true if every input of the split is deferred
    auto find_deferred_inputs = [&](int sid, std::vector<std::pair<int, int>> & out) {
        out.clear();
        const struct ggml_backend_sched_split * sp = &splits[sid];
        ggml_backend_t sp_backend = sched->backends[sp->backend_id];
        if (!defer_host_inputs || sched->callback_eval ||
                ggml_backend_dev_type(ggml_backend_get_device(sp_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return false;
        }
        for (int input_id = 0; input_id < sp->n_inputs; input_id++) {
            struct ggml_tensor * input = sp->inputs[input_id];
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
            if ((input->flags & GGML_TENSOR_FLAG_INPUT) || input->buffer == NULL ||
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                    ggml_backend_dev_type(ggml_backend_get_device(input_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            const struct ggml_tensor * input_cpy = tensor_copy(input, sp->backend_id, sched->cur_copy);
            int first_use = -1;
            for (int j = 0; j < sp->graph.n_nodes && first_use < 0; j++) {
                const struct ggml_tensor * node = sp->graph.nodes[j];
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    const struct ggml_tensor * src = node->src[s];
                    if (src && (src == input_cpy || src->view_src == input_cpy)) {
                        first_use = j;
                        break;
                    }
                }
            }
            if (first_use > 0) {
                out.emplace_back(first_use, input_id);
            }
        }
        std::sort(out.begin(), out.end());
        return !out.empty() && (int) out.size() == sp->n_inputs;
    };

    // the copy slot of the split must be free before its head runs
    auto wait_copy_slot = [&](int backend_id) {
        if (sched->events[backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_wait(sched->backends[backend_id], sched->events[backend_id][sched->cur_copy]);
        } else {
            synchronize_copy_slot(backend_id, sched->backends[backend_id]);
        }
    };

    // GGML_SCHED_QUEUE_AHEAD=1 (default 0, needs GGML_SCHED_DEFER_HOST_INPUTS and GGML_SCHED_VIEW_UID): while the device
    // still computes the inputs of a host split, the whole device split behind that host split is queued: its head, a
    // wait for the host, the copies of the host results and the rest. The launches then cost no time in which either
    // side is idle. Without it they run between the host split and the device split, with caches the host split evicted.
    static const bool queue_ahead_requested = getenv("GGML_SCHED_QUEUE_AHEAD") != NULL &&
            atoi(getenv("GGML_SCHED_QUEUE_AHEAD")) != 0;
    const bool queue_ahead = queue_ahead_requested && defer_host_inputs && sched->n_copies == 1 && !sched->callback_eval;
    int            queued_split   = -1; // device split that is queued completely
    uint32_t       queued_ticket  = 0;
    ggml_backend_t queued_backend = NULL;
    const struct ggml_backend_queue_ahead_i * queued_iface = NULL;
    auto release_queued = [&]() {
        if (queued_ticket != 0) {
            queued_iface->flag_set(queued_backend, queued_ticket);
            queued_ticket = 0;
        }
    };
    auto queue_iface = [&](ggml_backend_t backend) -> const struct ggml_backend_queue_ahead_i * {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev != NULL ? ggml_backend_dev_backend_reg(dev) : NULL;
        return reg == NULL ? NULL :
            (const struct ggml_backend_queue_ahead_i *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_queue_ahead");
    };
    // queues the device split sid behind the host split in front of it; nothing is queued if it returns false
    auto try_queue_split = [&](int sid, ggml_backend_t backend) {
        if (sid >= sched->n_splits || sched->backends[splits[sid].backend_id] != backend || !find_deferred_inputs(sid, prelaunch_inputs)) {
            return false;
        }
        const struct ggml_backend_queue_ahead_i * iface = queue_iface(backend);
        if (iface == NULL) {
            return false;
        }
        struct ggml_backend_sched_split * next = &splits[sid];
        const int n_def = (int) prelaunch_inputs.size();
        auto part = [&](int d) {
            return std::make_pair(d == 0 ? 0 : prelaunch_inputs[d - 1].first, d < n_def ? prelaunch_inputs[d].first : next->graph.n_nodes);
        };
        for (int d = 0; d <= n_def; d++) {
            const auto range = part(d);
            if (range.second > range.first) {
                struct ggml_cgraph gv = ggml_backend_sched_split_view(&next->graph, range.first, range.second);
                if (!iface->graph_ready(backend, &gv)) {
                    return false;
                }
            }
            if (d < n_def) {
                struct ggml_tensor * input = next->inputs[prelaunch_inputs[d].second];
                if (!iface->copy_ready(backend, input, tensor_copy(input, next->backend_id, sched->cur_copy))) {
                    return false;
                }
            }
        }
        for (int d = 0; d <= n_def; d++) {
            const auto range = part(d);
            if (range.second > range.first) {
                struct ggml_cgraph gv = ggml_backend_sched_split_view(&next->graph, range.first, range.second);
                const enum ggml_status ec = ggml_backend_graph_compute_async(backend, &gv);
                GGML_ASSERT(ec == GGML_STATUS_SUCCESS && "launching a captured graph failed");
            }
            if (d == 0) {
                queued_ticket = iface->flag_wait(backend);
                if (queued_ticket == 0) {
                    // only the head runs ahead, as without GGML_SCHED_QUEUE_AHEAD
                    prelaunched_split = sid;
                    return true;
                }
                queued_iface   = iface;
                queued_backend = backend;
            }
            if (d < n_def) {
                struct ggml_tensor * input     = next->inputs[prelaunch_inputs[d].second];
                struct ggml_tensor * input_cpy = tensor_copy(input, next->backend_id, sched->cur_copy);
                ggml_backend_tensor_set_async(backend, input_cpy, input->data, 0, ggml_nbytes(input));
            }
        }
        queued_split = sid;
        return true;
    };

    // GGML_SCHED_SPLIT_TIMING=1: host time per backend for the input phase (copies, waits for the producers) and the
    // compute call of each split (synchronous for the CPU, a launch for devices), printed every 256 graphs
    // (a value N > 1 prints every N graphs, e.g. 1 graph per prefill ubatch with N = 2 and one ubatch)
    static const int  split_timing_env = getenv("GGML_SCHED_SPLIT_TIMING") != NULL ? atoi(getenv("GGML_SCHED_SPLIT_TIMING")) : 0;
    static const bool split_timing = split_timing_env != 0;
    static const int64_t st_period = split_timing_env > 1 ? split_timing_env : 256;
    static int64_t st_in[GGML_SCHED_MAX_BACKENDS] = {}, st_cmp[GGML_SCHED_MAX_BACKENDS] = {}, st_n[GGML_SCHED_MAX_BACKENDS] = {};
    static int64_t st_graphs = 0, st_total = 0;
    const int64_t st_graph_start = split_timing ? ggml_time_us() : 0;
    int64_t st_t0 = 0, st_t1 = 0;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        if (split_id == queued_split) {
            queued_split = -1;
            continue;
        }
        ggml_backend_t readback_backend = NULL; // GGML_SCHED_QUEUE_AHEAD: readbacks queued but not waited for
        if (split_timing) {
            st_t0 = ggml_time_us();
        }
        int split_prefetch_slot = -1;
        ggml_tensor * prefetch_input_cpy = NULL;
        ggml_backend_buffer_t prefetch_saved_buffer = NULL;
        void * prefetch_saved_data = NULL;

        const bool prelaunched = split_id == prelaunched_split;
        if (prelaunched) {
            deferred_inputs.swap(prelaunch_inputs);
            prelaunched_split = -1;
        } else {
            find_deferred_inputs(split_id, deferred_inputs);
        }
        auto is_deferred = [&](int input_id) {
            for (const auto & d : deferred_inputs) {
                if (d.second == input_id) {
                    return true;
                }
            }
            return false;
        };

        // copy the input tensors to the split backend
        for (int input_id = 0; input_id < (prelaunched ? 0 : split->n_inputs); input_id++) {
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

            if (is_deferred(input_id)) {
                wait_copy_slot(split_backend_id);
                continue;
            }

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    synchronize_copy_slot(split_backend_id, split_backend);
                }
                copy_user_input(split_backend_id, split_backend, input, input_cpy);
            } else {
                // Large-batch MoE: skip routing-id readback and upload the full
                // expert tensor on a second stream so it overlaps prior compute.
                if (sched->prefetch_experts && !sched->callback_eval && split_prefetch_slot == -1 &&
                        split->graph.n_nodes > 0 && input->buffer) {
                    ggml_tensor * node = split->graph.nodes[0];
                    if (ggml_backend_sched_prefetch_eligible(input, node) && node->src[0] == input_cpy) {
                        // 2*n_expert (thecodacus) fired at pp64 and lost on 1660 Ti;
                        // 4*n_expert needs ~128 tokens at top-k 8.
                        const size_t padded_size = ggml_backend_sched_padded_size(split_backend, input);
                        if (ggml_backend_sched_prefetch_init(sched, split_backend, padded_size, false)) {
                            const int slot = sched->prefetch_cur;
                            sched->prefetch_cur = (sched->prefetch_cur + 1) % sched->prefetch_n_slots;
                            if (sched->prefetch_used[slot]) {
                                ggml_backend_event_wait(sched->prefetch_backend, sched->prefetch_free[slot]);
                            }
                            prefetch_input_cpy    = input_cpy;
                            prefetch_saved_buffer = input_cpy->buffer;
                            prefetch_saved_data   = input_cpy->data;
                            input_cpy->buffer = sched->prefetch_slots[slot];
                            input_cpy->data   = sched->prefetch_base[slot];
                            sched->prefetch_written[slot] = true;
                            if (!upload_weight(split, input_id, sched->prefetch_backend, input_cpy)) {
                                ggml_backend_tensor_set_async(sched->prefetch_backend, input_cpy, input->data, 0, ggml_nbytes(input));
                            }
                            ggml_backend_sched_clear_padding(sched->prefetch_backend, input_cpy, padded_size);
                            ggml_backend_event_record(sched->prefetch_ready[slot], sched->prefetch_backend);
                            ggml_backend_event_wait(split_backend, sched->prefetch_ready[slot]);
                            split_prefetch_slot = slot;
                            continue;
                        }
                    }
                }
                // a copy bound to a borrowed slot (slot 0 replaces the gallocr copy) overwrites the owner's data
                bool in_borrowed_slot = false;
                for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
                    if (sched->prefetch_borrowed[i] && (char *) input_cpy->data >= (char *) sched->prefetch_base[i] &&
                            (char *) input_cpy->data < (char *) sched->prefetch_base[i] + sched->prefetch_size[i]) {
                        sched->prefetch_written[i] = true;
                        in_borrowed_slot = true;
                    }
                }
                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    synchronize_copy_slot(split_backend_id, split_backend);
                }

                // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
                ggml_tensor * node = split->graph.nodes[0];
                if (split->graph.n_nodes > 0 &&
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(input->buffer) && (
                    (node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID)
                    //|| (node->src[1] == input_cpy && node->op == GGML_OP_ADD_ID) /* GGML_OP_ADD_ID weights are small and not worth splitting */
                    )) {

                    const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
                    const size_t expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];

                    synchronize_backend(input_backend);

                    fetch_used_ids(split, split_backend_id, input_id, n_expert);

                    // group consecutive experts and copy them together
                    auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                        const size_t expert_offset = first_id * expert_size;
                        const size_t expert_size_copy =  (last_id - first_id + 1) * expert_size;
                        const size_t padding = std::min<size_t>(expert_size, 512);
                        const size_t padding_end = last_id < n_expert - 1 ? padding : 0;

                        ggml_backend_tensor_set_async(split_backend,
                            input_cpy,
                            (const uint8_t *)input->data + expert_offset, expert_offset,
                            // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                            // this is necessary for MMQ in the CUDA backend
                            expert_size_copy + padding_end);
                    };

                    int id = 0;
                    while (!ggml_bitset_get(used_ids.data(), id)) {
                        id++;
                    }
                    int32_t first_id = id;
                    int32_t last_id = first_id;

                    for (++id; id < n_expert; ++id) {
                        if (!ggml_bitset_get(used_ids.data(), id)) {
                            continue;
                        }

                        if (id == last_id + 1) {
                            last_id = id;
                            continue;
                        }

                        copy_experts(first_id, last_id);

                        first_id = id;
                        last_id = id;
                    }
                    copy_experts(first_id, last_id);
                    if (in_borrowed_slot && last_id == n_expert - 1) {
                        ggml_backend_sched_clear_padding(split_backend, input_cpy, ggml_backend_sched_padded_size(split_backend, input));
                    }
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        static const bool async_d2h_copy = getenv("GGML_SCHED_ASYNC_D2H_COPY") != NULL &&
                                atoi(getenv("GGML_SCHED_ASYNC_D2H_COPY")) != 0;
                        const bool can_async_d2h = async_d2h_copy &&
                                input_backend->iface.get_tensor_async != NULL &&
                                ggml_backend_buffer_is_host(input_cpy->buffer);

                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                        } else {
                            synchronize_copy_slot(split_backend_id, split_backend);
                        }

                        if (can_async_d2h) {
                            // Queue the readback after the source graph on the
                            // source stream, then wait once at the CPU consumer.
                            // This preserves synchronous visibility for the
                            // following CPU split while avoiding a separate
                            // pre-copy source synchronization and copy stream.
                            ggml_backend_tensor_get_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));
                            if (queue_ahead && (readback_backend == NULL || readback_backend == input_backend) &&
                                    ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                                readback_backend = input_backend;
                            } else {
                                synchronize_backend(input_backend);
                            }
                        } else {
                            synchronize_backend(input_backend);
                            ggml_backend_tensor_copy(input, input_cpy);
                        }
                    }
                }
            }
        }

        flush_user_inputs(split_backend_id, split_backend);
        if (readback_backend != NULL) {
            ggml_backend_dev_t dev = ggml_backend_get_device(readback_backend);
            if (sched->queue_event_dev != dev) {
                ggml_backend_event_free(sched->queue_event);
                sched->queue_event     = ggml_backend_event_new(dev);
                sched->queue_event_dev = dev;
            }
            if (sched->queue_event == NULL) {
                synchronize_backend(readback_backend);
            } else {
                ggml_backend_event_record(sched->queue_event, readback_backend);
                if (try_queue_split(split_id + 1, readback_backend)) {
                    if (dedup_dst_sync) {
                        copy_slot_reusable[splits[split_id + 1].backend_id] = false;
                    }
                    ggml_backend_event_synchronize(sched->queue_event);
                } else {
                    synchronize_backend(readback_backend);
                }
            }
        }
        if (split_timing) {
            st_t1 = ggml_time_us();
            st_in[split_backend_id] += st_t1 - st_t0;
            st_n[split_backend_id]++;
        }

        if (!sched->callback_eval) {
            if (dedup_dst_sync) {
                copy_slot_reusable[split_backend_id] = false;
            }
            enum ggml_status ec = GGML_STATUS_SUCCESS;

            // a CPU split runs synchronously: launch the head of the next device split first
            if (split_id + 1 < sched->n_splits && queued_split != split_id + 1 && prelaunched_split != split_id + 1 &&
                    ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                    find_deferred_inputs(split_id + 1, prelaunch_inputs)) {
                struct ggml_backend_sched_split * next = &splits[split_id + 1];
                wait_copy_slot(next->backend_id);
                if (dedup_dst_sync) {
                    copy_slot_reusable[next->backend_id] = false;
                }
                struct ggml_cgraph gv = ggml_backend_sched_split_view(&next->graph, 0, prelaunch_inputs[0].first);
                ec = ggml_backend_graph_compute_async(sched->backends[next->backend_id], &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
                prelaunched_split = split_id + 1;
            }

            if (deferred_inputs.empty()) {
                ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
                if (queued_ticket != 0) {
                    ggml_backend_synchronize(split_backend); // the host split may run asynchronously
                    release_queued(); // also after an error: the queued work must not wait forever
                }
            } else {
                int j0 = prelaunched ? deferred_inputs[0].first : 0;
                for (size_t d = 0; d <= deferred_inputs.size() && ec == GGML_STATUS_SUCCESS; d++) {
                    const int j1 = d < deferred_inputs.size() ? deferred_inputs[d].first : split->graph.n_nodes;
                    if (j1 > j0) {
                        struct ggml_cgraph gv = ggml_backend_sched_split_view(&split->graph, j0, j1);
                        ec = ggml_backend_graph_compute_async(split_backend, &gv);
                        j0 = j1;
                    }
                    if (d < deferred_inputs.size() && ec == GGML_STATUS_SUCCESS) {
                        struct ggml_tensor * input = split->inputs[deferred_inputs[d].second];
                        ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
                        struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
                        if (!split_backend->iface.cpy_tensor_async ||
                                !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                            synchronize_backend(input_backend);
                            ggml_backend_tensor_copy(input, input_cpy);
                        }
                    }
                }
            }
            if (split_prefetch_slot != -1) {
                ggml_backend_event_record(sched->prefetch_free[split_prefetch_slot], split_backend);
                sched->prefetch_used[split_prefetch_slot] = true;
                prefetch_input_cpy->buffer = prefetch_saved_buffer;
                prefetch_input_cpy->data   = prefetch_saved_data;
            }
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                if (dedup_dst_sync) {
                    copy_slot_reusable[split_backend_id] = false;
                }
                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                synchronize_backend(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // record the event of this copy
        if (split->n_inputs > 0) {
            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
            }
        }
        if (split_timing) {
            st_cmp[split_backend_id] += ggml_time_us() - st_t1;
        }
    }

    if (split_timing) {
        st_total += ggml_time_us() - st_graph_start;
        if (++st_graphs == st_period) {
            for (int b = 0; b < sched->n_backends; ++b) {
                if (st_n[b] > 0) {
                    // stderr: the server filters the library log
                    fprintf(stderr, "%s: %-8s splits/graph %5.1f  inputs %8.1f us  compute %8.1f us (per graph)\n", __func__,
                        ggml_backend_name(sched->backends[b]), st_n[b]/(double)st_period, st_in[b]/(double)st_period, st_cmp[b]/(double)st_period);
                }
                st_in[b] = st_cmp[b] = st_n[b] = 0;
            }
            fprintf(stderr, "%s: total %.1f us per graph\n", __func__, st_total/(double)st_period);
            st_graphs = 0;
            st_total  = 0;
        }
    }

    return GGML_STATUS_SUCCESS;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;
    sched->graph_size = graph_size;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->debug_graph_size = 0;
    sched->debug_prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    const char * GGML_SCHED_PREFETCH_EXPERTS = getenv("GGML_SCHED_PREFETCH_EXPERTS");
    const int prefetch_n_slots = GGML_SCHED_PREFETCH_EXPERTS ? atoi(GGML_SCHED_PREFETCH_EXPERTS) : 0;
    sched->prefetch_experts = op_offload && prefetch_n_slots > 0;
    sched->prefetch_n_slots = prefetch_n_slots <= 1 ? 3 : std::min(prefetch_n_slots, GGML_SCHED_MAX_PREFETCH_SLOTS);

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }
    if (sched->prefetch_backend) {
        ggml_backend_synchronize(sched->prefetch_backend);
        for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
            ggml_backend_event_free(sched->prefetch_ready[i]);
            ggml_backend_event_free(sched->prefetch_free[i]);
            ggml_backend_sched_prefetch_slot_free(sched, i);
        }
        ggml_backend_free(sched->prefetch_backend);
    }
    ggml_backend_event_free(sched->queue_event);
    for (int i = 0; i < sched->n_plans; i++) {
        ggml_backend_sched_plan_free(sched->plans[i]);
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    free(sched->splits);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

static void ggml_backend_sched_plan_swap(ggml_backend_sched_t sched, ggml_backend_sched_plan * p) {
    std::swap(sched->is_reset,              p->is_reset);
    std::swap(sched->is_alloc,              p->is_alloc);
    std::swap(sched->hash_set,              p->hash_set);
    std::swap(sched->hv_tensor_backend_ids, p->hv_tensor_backend_ids);
    std::swap(sched->hv_tensor_copies,      p->hv_tensor_copies);
    std::swap(sched->node_backend_ids,      p->node_backend_ids);
    std::swap(sched->leaf_backend_ids,      p->leaf_backend_ids);
    std::swap(sched->prev_node_backend_ids, p->prev_node_backend_ids);
    std::swap(sched->prev_leaf_backend_ids, p->prev_leaf_backend_ids);
    std::swap(sched->graph,                 p->graph);
    std::swap(sched->splits,                p->splits);
    std::swap(sched->n_splits,              p->n_splits);
    std::swap(sched->splits_capacity,       p->splits_capacity);
    std::swap(sched->graph_inputs,          p->graph_inputs);
    std::swap(sched->n_graph_inputs,        p->n_graph_inputs);
    std::swap(sched->ctx,                   p->ctx);
    std::swap(sched->context_buffer,        p->context_buffer);
    std::swap(sched->plan_key,              p->key);
    std::swap(sched->plan_key_n_nodes,      p->key_n_nodes);
    std::swap(sched->plan_gen,              p->gen);
}

// arrays of a plan, sized as ggml_backend_sched_new sizes the scheduler's
static void ggml_backend_sched_plan_arrays(ggml_backend_sched_t sched, ggml_backend_sched_plan * p) {
    const size_t graph_size = sched->graph_size;
    p->hash_set              = ggml_hash_set_new(graph_size);
    p->hv_tensor_backend_ids = (int *) malloc(p->hash_set.size * sizeof(p->hv_tensor_backend_ids[0]));
    p->hv_tensor_copies      = (ggml_tensor **) malloc(p->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
    const size_t nodes_size = graph_size + graph_size*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    p->node_backend_ids      = (int *) calloc(nodes_size, sizeof(int));
    p->leaf_backend_ids      = (int *) calloc(nodes_size, sizeof(int));
    p->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(int));
    p->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(int));
    p->splits_capacity = 16;
    p->splits          = (ggml_backend_sched_split *) calloc(p->splits_capacity, sizeof(p->splits[0]));
    p->context_buffer  = (char *) malloc(sched->context_buffer_size);
    // the hash arrays are filled by the reset that follows a swap
    p->is_reset = false;
    p->is_alloc = false;
    p->arrays   = true;
}

static void ggml_backend_sched_plan_free(ggml_backend_sched_plan * p) {
    if (p->arrays) {
        ggml_free(p->ctx);
        ggml_hash_set_free(&p->hash_set);
        free(p->splits);
        free(p->hv_tensor_backend_ids);
        free(p->hv_tensor_copies);
        free(p->node_backend_ids);
        free(p->leaf_backend_ids);
        free(p->prev_node_backend_ids);
        free(p->prev_leaf_backend_ids);
        free(p->context_buffer);
        free(p->graph.nodes);
        free(p->graph.leafs);
    }
    delete p;
}

static bool ggml_backend_sched_plan_valid(ggml_backend_sched_t sched, const ggml_backend_sched_plan * p) {
    return p->key != nullptr && p->is_alloc && p->gen == ggml_gallocr_get_generation(sched->galloc);
}

// before a reset: the current state goes into a free, stale or least recently used plan if plan_set marked it
static void ggml_backend_sched_plan_stash(ggml_backend_sched_t sched) {
    if (sched->plan_key == nullptr) {
        return;
    }
    if (!sched->is_alloc || sched->plan_gen != ggml_gallocr_get_generation(sched->galloc)) {
        sched->plan_key = nullptr;
        return;
    }
    ggml_backend_sched_plan * slot = nullptr;
    for (int i = 0; i < sched->n_plans; i++) {
        ggml_backend_sched_plan * p = sched->plans[i];
        if (!ggml_backend_sched_plan_valid(sched, p)) {
            slot = p;
            break;
        }
        if (slot == nullptr || p->used < slot->used) {
            slot = p;
        }
    }
    if (slot == nullptr || (ggml_backend_sched_plan_valid(sched, slot) && sched->n_plans < GGML_SCHED_MAX_PLANS)) {
        slot = new ggml_backend_sched_plan();
        sched->plans[sched->n_plans++] = slot;
    }
    if (!slot->arrays) {
        ggml_backend_sched_plan_arrays(sched, slot);
    }
    ggml_backend_sched_plan_swap(sched, slot);
    slot->used = ++sched->plan_clock;
    // the scheduler now holds the arrays of the dropped plan (or new ones): the reset clears them
    sched->plan_key = nullptr;
    sched->is_alloc = false;
    sched->is_reset = false;
}

void ggml_backend_sched_plan_set(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    GGML_ASSERT(sched->is_alloc);
    sched->plan_key         = graph;
    sched->plan_key_n_nodes = graph->n_nodes;
    sched->plan_gen         = ggml_gallocr_get_generation(sched->galloc);
}

bool ggml_backend_sched_plan_use(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    const uint64_t gen = ggml_gallocr_get_generation(sched->galloc);
    if (sched->is_alloc && sched->plan_key == graph && sched->plan_key_n_nodes == graph->n_nodes && sched->plan_gen == gen) {
        return true;
    }
    for (int i = 0; i < sched->n_plans; i++) {
        ggml_backend_sched_plan * p = sched->plans[i];
        if (p->key == graph && p->key_n_nodes == graph->n_nodes && ggml_backend_sched_plan_valid(sched, p)) {
            // the current state takes the plan's place, kept only if it is a valid plan itself
            const bool keep = sched->plan_key != nullptr && sched->is_alloc && sched->plan_gen == gen;
            ggml_backend_sched_plan_swap(sched, p);
            if (!keep) {
                p->key = nullptr;
            }
            p->used = ++sched->plan_clock;
            return true;
        }
    }
    return false;
}

void ggml_backend_sched_plan_forget(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    if (sched->plan_key == graph) {
        sched->plan_key = nullptr;
    }
    for (int i = 0; i < sched->n_plans; i++) {
        if (sched->plans[i]->key == graph) {
            sched->plans[i]->key = nullptr;
        }
    }
}

void ggml_backend_sched_plan_clear(ggml_backend_sched_t sched) {
    sched->plan_key = nullptr;
    for (int i = 0; i < sched->n_plans; i++) {
        sched->plans[i]->key = nullptr;
    }
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_plan_stash(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    // the split below overwrites the current state: keep a marked plan first
    if (sched->plan_key != nullptr) {
        ggml_backend_sched_reset(sched);
    }

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (sched->prefetch_backend) {
        ggml_backend_synchronize(sched->prefetch_backend);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_prefetch_release(ggml_backend_sched_t sched) {
    if (sched == NULL || sched->prefetch_backend == NULL) {
        return;
    }

    bool has_slots = false;
    for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
        has_slots = has_slots || sched->prefetch_slots[i] != NULL;
    }
    if (!has_slots) {
        return;
    }

    ggml_backend_sched_synchronize(sched);
    ggml_backend_synchronize(sched->prefetch_backend);
    for (int i = 0; i < GGML_SCHED_MAX_PREFETCH_SLOTS; i++) {
        ggml_backend_sched_prefetch_slot_free(sched, i);
    }
    sched->prefetch_cur = 0;
}

void ggml_backend_sched_set_prefetch_provider(ggml_backend_sched_t sched,
        ggml_backend_sched_prefetch_get_t get, ggml_backend_sched_prefetch_put_t put, void * user) {
    GGML_ASSERT(sched);
    GGML_ASSERT((get == NULL) == (put == NULL));
    sched->prefetch_get           = get;
    sched->prefetch_put           = put;
    sched->prefetch_provider_user = user;
}

void ggml_backend_sched_set_prefetch_borrow_only(ggml_backend_sched_t sched, bool borrow_only) {
    GGML_ASSERT(sched);
    sched->prefetch_borrow_only = borrow_only;
}

void ggml_backend_sched_set_weight_reader(ggml_backend_sched_t sched,
        const struct ggml_backend_sched_weight_reader * reader) {
    GGML_ASSERT(sched);
    sched->weight_reader = reader ? *reader : ggml_backend_sched_weight_reader{};
}

void ggml_backend_sched_set_compute_provider(ggml_backend_sched_t sched,
        ggml_gallocr_borrow_get_t get, ggml_gallocr_borrow_put_t put, void * user) {
    GGML_ASSERT(sched);
    ggml_gallocr_set_borrow(sched->galloc, get, put, user);
}

bool ggml_backend_sched_compute_release(ggml_backend_sched_t sched, bool borrowed_only) {
    GGML_ASSERT(sched);
    ggml_backend_sched_synchronize(sched);
    return ggml_gallocr_release(sched->galloc, borrowed_only);
}

uint64_t ggml_backend_sched_get_alloc_generation(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return ggml_gallocr_get_generation(sched->galloc);
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
