#pragma once

#include <cstddef>
#include <cstdint>

namespace nanoinfer::detail {

__device__ inline std::size_t physical_kv_position(
    std::size_t logical, const std::int32_t* block_table, std::size_t block_size) {
    if (block_table == nullptr) {
        return logical;
    }
    return static_cast<std::size_t>(block_table[logical / block_size]) * block_size + logical % block_size;
}

}  // namespace nanoinfer::detail
