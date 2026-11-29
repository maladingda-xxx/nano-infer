#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

namespace nanoinfer {

// Causal GQA over contiguous FP32, FP16 or BF16 [batch, head, sequence, head_dim].
// Key and value share their shape. Output has the query shape. The two scratch
// buffers are [batch, query_heads, queries, keys]. Keep all storage on the
// stream device until completion. Output and scratch must be distinct.
void gqa_attention(const Tensor& query, const Tensor& key, const Tensor& value, std::size_t query_start,
                   Tensor& scores, Tensor& probabilities, Tensor& output, const Stream& stream);

}  // namespace nanoinfer
