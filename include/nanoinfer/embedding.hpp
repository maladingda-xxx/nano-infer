#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

namespace nanoinfer {

// Appends the embedding width to the token shape, including scalar and empty shapes.
Shape embedding_output_shape(const Shape& weights, const Shape& tokens);

// Enqueues a row gather. All tensors must be on the stream device and writable
// storage must be distinct from the inputs. Keep the tensors alive until completion.
// invalid_id must be an INT32 scalar. Check it after synchronization before using
// output. Zero is success and one indicates invalid IDs, whose rows are zeroed.
void embedding(const Tensor& weights, const Tensor& tokens, Tensor& output,
               Tensor& invalid_id, const Stream& stream);

}  // namespace nanoinfer
