#include "nanoinfer/buffer.hpp"

#include "cuda_device_guard.hpp"

#include <new>

namespace nanoinfer {
namespace {

void* allocate(Device device, std::size_t size_bytes) {
    if (size_bytes == 0) {
        return nullptr;
    }
    if (!device.is_cuda()) {
        return ::operator new(size_bytes);
    }

    const detail::CudaDeviceGuard guard(device);
    void* pointer = nullptr;
    NANOINFER_CUDA_CHECK(cudaMalloc(&pointer, size_bytes));
    return pointer;
}

}  // namespace

Buffer::Buffer(Device device, std::size_t size_bytes)
    : size_bytes_(size_bytes), data_(allocate(device, size_bytes), Deleter{device}) {}

void Buffer::Deleter::operator()(void* pointer) const noexcept {
    if (device.is_cuda()) {
        detail::cleanup_on_device(device, "cudaFree", [pointer] { return cudaFree(pointer); });
    } else {
        ::operator delete(pointer);
    }
}

}  // namespace nanoinfer
