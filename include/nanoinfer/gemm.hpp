#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

namespace nanoinfer {

enum class GemmAlgorithm { Naive, Tiled };

// Input [M, K] and row-major weights [N, K] produce [M, N].
Shape gemm_output_shape(const Shape& input, const Shape& weights);

// Enqueues output = input @ weights.T for contiguous FP32 or FP16 tensors.
// All tensors must use the stream's CUDA device and the same dtype. Keep them
// alive through completion and use output storage distinct from both inputs.
void gemm(const Tensor& input, const Tensor& weights, Tensor& output, const Stream& stream,
          GemmAlgorithm algorithm = GemmAlgorithm::Tiled);

}  // namespace nanoinfer
