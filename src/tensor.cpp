#include "nanoinfer/tensor.hpp"

#include "cuda_device_guard.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nanoinfer {
namespace {

std::size_t checked_multiply(std::size_t lhs, std::size_t rhs, const char* message) {
    if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
        throw std::overflow_error(message);
    }
    return lhs * rhs;
}

}  // namespace

std::size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::Float16:
        case DType::BFloat16:
            return 2;
        case DType::Float32:
        case DType::Int32:
            return 4;
        case DType::Int64:
            return 8;
    }
    throw std::invalid_argument("Unsupported tensor dtype");
}

Shape::Shape(std::initializer_list<std::size_t> extents) : Shape(std::vector<std::size_t>(extents)) {}

Shape::Shape(std::vector<std::size_t> extents) : extents_(std::move(extents)) {
    (void)element_count();
}

std::size_t Shape::element_count() const {
    if (std::find(extents_.begin(), extents_.end(), 0) != extents_.end()) {
        return 0;
    }
    std::size_t count = 1;
    for (const auto extent : extents_) {
        count = checked_multiply(count, extent, "Tensor element count exceeds size_t");
    }
    return count;
}

Tensor::Tensor(Device device, DType dtype, Shape shape)
    : dtype_(dtype),
      shape_(std::move(shape)),
      storage_(device, checked_multiply(shape_.element_count(), dtype_size(dtype), "Tensor byte size exceeds size_t")) {}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        storage_ = std::move(other.storage_);
        dtype_ = other.dtype_;
        shape_ = std::move(other.shape_);
    }
    return *this;
}

void Tensor::copy_from(const Tensor& source) {
    if (dtype_ != source.dtype_ || shape_ != source.shape_ || size_bytes() != source.size_bytes()) {
        throw std::invalid_argument("Tensor copy requires matching shapes, dtypes and storage sizes");
    }
    const auto destination_device = device();
    const auto source_device = source.device();
    if (destination_device.is_cuda() && source_device.is_cuda() && destination_device != source_device) {
        throw std::invalid_argument("Cross-device CUDA tensor copies are not supported");
    }
    if (this == &source || size_bytes() == 0) {
        return;
    }
    if (!destination_device.is_cuda() && !source_device.is_cuda()) {
        std::memcpy(data(), source.data(), size_bytes());
        return;
    }

    auto direction = cudaMemcpyDeviceToDevice;
    if (!source_device.is_cuda()) {
        direction = cudaMemcpyHostToDevice;
    } else if (!destination_device.is_cuda()) {
        direction = cudaMemcpyDeviceToHost;
    }
    const detail::CudaDeviceGuard guard(destination_device.is_cuda() ? destination_device : source_device);
    NANOINFER_CUDA_CHECK(cudaMemcpyAsync(data(), source.data(), size_bytes(), direction, cudaStreamLegacy));
    NANOINFER_CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
}

}  // namespace nanoinfer
