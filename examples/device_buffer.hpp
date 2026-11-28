#pragma once

#include "cuda_check.hpp"

#include <cstddef>
#include <memory>

namespace nanoinfer::example {

struct DeviceFree {
    void operator()(void* pointer) const noexcept {
        // Cleanup cannot throw during stack unwinding.
        (void)cudaFree(pointer);
    }
};

template <typename T>
auto allocate_device(std::size_t count) {
    void* pointer = nullptr;
    CUDA_CHECK(cudaMalloc(&pointer, count * sizeof(T)));
    return std::unique_ptr<T, DeviceFree>(static_cast<T*>(pointer));
}

}  // namespace nanoinfer::example
