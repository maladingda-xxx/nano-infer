#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

namespace nanoinfer {

enum class ReductionKind { Sum, Max };
enum class ReductionAlgorithm { SharedMemory, WarpShuffle };

// Removes the last dimension of a tensor with rank at least one.
Shape reduction_output_shape(const Shape& input);

// Enqueues a last-axis reduction from FP32 or FP16 to FP32. Keep the distinct
// input and output tensors alive on the stream's CUDA device until completion.
// An empty row sums to zero. Max requires a nonempty last dimension.
void reduce_last(const Tensor& input, Tensor& output, ReductionKind kind, const Stream& stream,
                 ReductionAlgorithm algorithm = ReductionAlgorithm::WarpShuffle);

}  // namespace nanoinfer
