#pragma once

#include "nanoinfer/gemm.hpp"

namespace nanoinfer::detail {

struct GemmDimensions {
    std::size_t rows;
    std::size_t columns;
    std::size_t inner;
};

GemmDimensions check_gemm_tensors(const Tensor& input, const Tensor& weights, const Tensor& output, Device device);

// Validates contiguous buffers and handles empty products on the given stream.
// Returns true when the caller still needs to enqueue a product.
bool prepare_gemm(const void* input, const void* weights, void* output, GemmDimensions dims,
                  int element_bytes, Device device, cudaStream_t stream);

void launch_gemm(const void* input, const void* weights, void* output, GemmDimensions dims,
                 int element_bytes, GemmAlgorithm algorithm, Device device, cudaStream_t stream);

}  // namespace nanoinfer::detail
