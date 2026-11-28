#pragma once

#include "nanoinfer/attention.hpp"

#include <cstdint>

namespace nanoinfer::detail {

struct AttentionDimensions {
    std::size_t batch;
    std::size_t query_heads;
    std::size_t kv_heads;
    std::size_t queries;
    std::size_t keys;
    std::size_t width;
    std::size_t query_start;
    // Zero uses a compact head plane with keys rows.
    std::size_t key_stride = 0;
    const std::int32_t* block_table = nullptr;
    std::size_t block_size = 0;
};

void launch_attention(const void* query, const void* key, const void* value, void* scores,
                      void* probabilities, void* output, AttentionDimensions dims, int element_bytes,
                      Device device, cudaStream_t stream);

}  // namespace nanoinfer::detail
