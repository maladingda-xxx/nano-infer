#pragma once

#include "nanoinfer/reduction.hpp"

namespace nanoinfer::detail {

// Both pointers refer to contiguous, correctly sized storage on device.
void launch_reduction(const void* input, float* output, std::size_t rows, std::size_t width,
                      int element_bytes, ReductionKind kind, ReductionAlgorithm algorithm,
                      Device device, cudaStream_t stream);

}  // namespace nanoinfer::detail
