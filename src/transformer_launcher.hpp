#pragma once

#include "nanoinfer/transformer_ops.hpp"

#include <cstdint>

namespace nanoinfer::detail {

// Raw inputs must be contiguous and correctly sized. Output cannot alias any input.
void launch_rms_norm(const void* input, const void* weight, void* output, std::size_t rows, std::size_t width,
                     float epsilon, int element_bytes, Device device, cudaStream_t stream);
void launch_rope(const void* input, const void* cosine, const void* sine, void* output, std::size_t count,
                 std::size_t length, std::size_t width, int element_bytes, Device device, cudaStream_t stream);
void launch_activation(const void* input, const void* up, void* output, std::size_t count, bool fused,
                       int element_bytes, Device device, cudaStream_t stream);
void launch_argmax(const void* input, std::int64_t* output, std::size_t rows, std::size_t width,
                   int element_bytes, Device device, cudaStream_t stream);

}  // namespace nanoinfer::detail
