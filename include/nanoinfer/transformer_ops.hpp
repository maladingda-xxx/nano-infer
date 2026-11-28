#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

namespace nanoinfer {

// All operators enqueue on stream. Keep tensor storage alive until completion.
// The contiguous inputs share the stream's CUDA device and FP32 or FP16 dtype.
// Output storage is distinct from every input.
void rms_norm(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output, const Stream& stream);
void apply_rope(const Tensor& input, const Tensor& cosine, const Tensor& sine, Tensor& output, const Stream& stream);
void silu(const Tensor& input, Tensor& output, const Stream& stream);
void swiglu(const Tensor& gate, const Tensor& up, Tensor& output, const Stream& stream);

// INT64 output with the last dimension removed. Ties and NaNs select the first index.
void argmax_last(const Tensor& input, Tensor& output, const Stream& stream);

}  // namespace nanoinfer
