#pragma once

#include "nanoinfer/cuda_check.hpp"
#include "nanoinfer/device.hpp"

#include <cstdio>
#include <exception>

namespace nanoinfer::detail {

inline void report_cuda_cleanup(cudaError_t status, const char* operation) noexcept {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "NanoInfer CUDA cleanup: %s: %s\n", operation, cudaGetErrorString(status));
    }
}

class CudaDeviceGuard {
public:
    explicit CudaDeviceGuard(Device device) {
        NANOINFER_CUDA_CHECK(cudaGetDevice(&previous_));
        if (device.index() != previous_) {
            NANOINFER_CUDA_CHECK(cudaSetDevice(device.index()));
            changed_ = true;
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

    ~CudaDeviceGuard() noexcept {
        if (changed_) {
            report_cuda_cleanup(cudaSetDevice(previous_), "cudaSetDevice (restore)");
        }
    }

private:
    int previous_ = 0;
    bool changed_ = false;
};

template <typename Release>
void cleanup_on_device(Device device, const char* operation, Release release) noexcept {
    try {
        const CudaDeviceGuard guard(device);
        report_cuda_cleanup(release(), operation);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "NanoInfer CUDA cleanup: %s: %s\n", operation, error.what());
    } catch (...) {
        std::fprintf(stderr, "NanoInfer CUDA cleanup: %s: could not select the owning device\n", operation);
    }
}

}  // namespace nanoinfer::detail
