#pragma once

#include "nanoinfer/tensor.hpp"

#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace nanoinfer::detail {

inline void check_float_device(Device device, DType dtype) {
    if (!device.is_cuda() || (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16)) {
        throw std::invalid_argument("Operator requires CUDA FP32, FP16 or BF16 input");
    }
}

inline std::size_t checked_product(std::size_t first, std::size_t second) {
    if (second && first > std::numeric_limits<std::size_t>::max() / second) {
        throw std::overflow_error("Operator buffer size exceeds size_t");
    }
    return first * second;
}

inline void check_tensors(const Tensor& input, std::initializer_list<const Tensor*> others, Device device) {
    if (!device.is_cuda() || input.device() != device ||
        (input.dtype() != DType::Float32 && input.dtype() != DType::Float16 &&
         input.dtype() != DType::BFloat16)) {
        throw std::invalid_argument("Operator requires CUDA FP32, FP16 or BF16 input on the stream device");
    }
    for (const auto* tensor : others) {
        if (tensor->device() != device || tensor->dtype() != input.dtype()) {
            throw std::invalid_argument("Operator tensors must share the input device and dtype");
        }
    }
}

inline void check_output(const void* output, std::initializer_list<const void*> inputs) {
    if (output == nullptr) {
        throw std::invalid_argument("Operator requires valid, distinct CUDA buffers");
    }
    for (const auto* input : inputs) {
        if (input == nullptr || input == output) {
            throw std::invalid_argument("Operator requires valid, distinct CUDA buffers");
        }
    }
}

}  // namespace nanoinfer::detail
