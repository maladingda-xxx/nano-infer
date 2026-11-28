#pragma once

#include "nanoinfer/device.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace nanoinfer::detail {

// Pointers refer to contiguous, correctly sized CUDA storage on device.
// The caller must keep storage alive until the supplied stream completes.
void launch_embedding(const void* weights, const void* tokens, void* output,
                      std::int32_t* invalid_id, std::size_t vocab, std::size_t width,
                      std::size_t count, int element_bytes, int token_bytes,
                      Device device, cudaStream_t stream);

}  // namespace nanoinfer::detail
