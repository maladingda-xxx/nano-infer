#pragma once

#include "nanoinfer/softmax.hpp"

namespace nanoinfer::detail {

// Both pointers refer to distinct contiguous, correctly sized storage on device.
void launch_softmax(const void* input, void* output, std::size_t rows, std::size_t width,
                    int element_bytes, Device device, cudaStream_t stream);

}  // namespace nanoinfer::detail
