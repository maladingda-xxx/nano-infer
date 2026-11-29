#pragma once

#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

#include <cstddef>
#include <cstdint>

namespace nanoinfer::detail {

void qwen_rotary_tables(void* cosine, void* sine, std::size_t tokens, std::size_t width,
                        std::size_t start, float theta, DType dtype, cudaStream_t stream);
void qwen_pack_projection(const float* input, const void* bias, void* output,
                           std::size_t tokens, std::size_t heads, std::size_t width, DType dtype, cudaStream_t stream);
void qwen_unpack_attention(const void* input, void* output, std::size_t tokens, std::size_t heads,
                            std::size_t width, DType dtype, cudaStream_t stream);
void qwen_add_residual(void* hidden, const void* delta, std::size_t count, DType dtype, cudaStream_t stream);
void qwen_append_cache(const void* key, const void* value, void* cached_key, void* cached_value, std::size_t heads,
                       std::size_t tokens, std::size_t width, std::size_t start, std::size_t capacity,
                       DType dtype, cudaStream_t stream, const std::int32_t* block_table = nullptr,
                       std::size_t block_size = 0);

}  // namespace nanoinfer::detail
