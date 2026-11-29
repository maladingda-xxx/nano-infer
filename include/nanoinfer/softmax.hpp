#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

namespace nanoinfer {

// Enqueues FP32-accumulated last-axis softmax on a rank-one or higher FP32, FP16 or BF16 tensor.
// Output has the same shape and dtype. Keep both tensors on the stream's CUDA
// device in distinct storage until completion. Empty tensors enqueue no work.
void softmax_last(const Tensor& input, Tensor& output, const Stream& stream);

}  // namespace nanoinfer
