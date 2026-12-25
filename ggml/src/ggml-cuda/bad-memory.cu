#include "bad-memory.cuh"

#include "ggml-impl.h"

#include <cstdint>
#include <cstdlib>

#ifdef __linux__
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

// CUDA cannot choose physical memory, the kernel driver can place an allocation at a fixed address.
// Layouts and values: nvos.h of NVIDIA's open-gpu-kernel-modules, checked with 595.104.02.
// A driver with another interface refuses the call, then the page is not held.

struct nv_alloc_call { // NVOS64_PARAMETERS
    uint32_t root, parent, handle, cls;
    uint64_t params, rights;
    uint32_t params_size, flags;
    int32_t  status;
    uint32_t pad;
};

struct nv_device_params { // NV0080_ALLOC_PARAMETERS, zero is the first card
    uint32_t device_id, client_share, target_client, target_device, flags, pad0;
    uint64_t va_size, va_start, va_limit;
    uint32_t va_mode, pad1;
};

struct nv_memory_params { // NV_MEMORY_ALLOCATION_PARAMS
    uint32_t owner, type, flags, width, height;
    int32_t  pitch;
    uint32_t attr, attr2, format, compr_covg, zcull_covg, pad0;
    uint64_t range_lo, range_hi, size, alignment, offset, limit, address;
    uint32_t ctag_offset, va_space, internal_flags, tag;
    int32_t  numa_node;
    uint32_t pad1;
};

static_assert(sizeof(nv_alloc_call) == 48 && sizeof(nv_device_params) == 56 && sizeof(nv_memory_params) == 128, "driver interface");

static int nv_alloc(int fd, uint32_t root, uint32_t parent, uint32_t & handle, uint32_t cls, void * params, uint32_t size) {
    nv_alloc_call call = {};
    call.root        = root;
    call.parent      = parent;
    call.handle      = handle;
    call.cls         = cls;
    call.params      = (uint64_t) (uintptr_t) params;
    call.params_size = size;
    if (ioctl(fd, _IOWR('F', 0x2b, nv_alloc_call), &call) != 0) { // NV_ESC_RM_ALLOC
        return -1;
    }
    handle = call.handle;
    return call.status;
}

void ggml_cuda_hold_bad_memory() {
    const char * list = getenv("GGML_CUDA_BAD_MEMORY");
    if (list == nullptr || *list == '\0') {
        return;
    }

    // both files stay open: closing them gives the pages back
    const int ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    const int gpu = open("/dev/nvidia0",   O_RDWR | O_CLOEXEC);

    uint32_t root   = 0;
    uint32_t device = 0xcaf00001;
    nv_device_params dev = {};
    int status = ctl < 0 || gpu < 0 ? -1 : nv_alloc(ctl, 0, 0, root, 0x41, nullptr, 0); // NV01_ROOT_CLIENT
    if (status == 0) {
        status = nv_alloc(ctl, root, root, device, 0x80, &dev, sizeof(dev)); // NV01_DEVICE_0
    }
    if (status != 0) {
        GGML_LOG_WARN("%s: faulty memory is NOT held, no access to the driver (0x%x)\n", __func__, status);
        if (ctl >= 0) { close(ctl); }
        if (gpu >= 0) { close(gpu); }
        return;
    }

    for (const char * p = list; *p != '\0';) {
        char * end = nullptr;
        const uint64_t addr = strtoull(p, &end, 0);
        if (end == p || (*end != '\0' && *end != ',')) {
            GGML_LOG_WARN("%s: GGML_CUDA_BAD_MEMORY: '%s' is not an address\n", __func__, p);
            return;
        }
        p = *end == ',' ? end + 1 : end;

        nv_memory_params mem = {};
        mem.owner  = 0x6c6c616d;              // any value but 0
        mem.flags  = 0x10;                    // NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE
        mem.attr   = (2u << 23) | (2u << 27); // 64 KiB page, contiguous
        mem.size   = 64 * 1024;
        mem.offset = addr & ~(uint64_t) 0xffff;
        const uint64_t page = mem.offset;

        uint32_t handle = 0;
        status = nv_alloc(ctl, root, device, handle, 0x40, &mem, sizeof(mem)); // NV01_MEMORY_LOCAL_USER
        if (status == 0 && mem.offset == page) {
            GGML_LOG_INFO("%s: faulty memory at 0x%llx is held\n", __func__, (unsigned long long) addr);
        } else if (status == 0x51) { // NV_ERR_NO_MEMORY
            GGML_LOG_INFO("%s: faulty memory at 0x%llx already belongs to another program\n", __func__, (unsigned long long) addr);
        } else {
            GGML_LOG_WARN("%s: faulty memory at 0x%llx is NOT held (0x%x)\n", __func__, (unsigned long long) addr, status);
        }
    }
}
#else
void ggml_cuda_hold_bad_memory() {
    if (getenv("GGML_CUDA_BAD_MEMORY") != nullptr) {
        GGML_LOG_WARN("%s: GGML_CUDA_BAD_MEMORY works on Linux only\n", __func__);
    }
}
#endif
