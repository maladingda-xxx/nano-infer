#include "qwen2_kernels.hpp"

#include "kv_block_mapping.cuh"
#include "nanoinfer/cuda_check.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace nanoinfer::detail {
namespace {

constexpr unsigned threads = 256;

unsigned element_blocks(std::size_t count) {
    return static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
}

template <typename T>
__global__ void rotary_tables(T* cosine, T* sine, std::size_t count, std::size_t width,
                              std::size_t start, float theta) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto position = i / width + start;
        const float exponent = static_cast<float>(2 * (i % (width / 2))) / static_cast<float>(width);
        const float angle = static_cast<float>(position) * (1.0f / powf(theta, exponent));
        cosine[i] = static_cast<T>(cosf(angle));
        sine[i] = static_cast<T>(sinf(angle));
    }
}

template <typename T>
__global__ void pack_projection(const float* input, const T* bias, T* output,
                                std::size_t count, std::size_t tokens, std::size_t heads, std::size_t width) {
    const std::size_t stride = blockDim.x * gridDim.x;
    const auto channels = heads * width;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto feature = (i / width / tokens) * width + i % width;
        const auto token = i / width % tokens;
        output[i] = static_cast<T>(input[token * channels + feature] + static_cast<float>(bias[feature]));
    }
}

template <typename T>
__global__ void unpack_attention(const T* input, T* output, std::size_t count,
                                 std::size_t tokens, std::size_t heads, std::size_t width) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto head = i / width % heads;
        const auto token = i / width / heads;
        output[i] = input[(head * tokens + token) * width + i % width];
    }
}

template <typename T>
__global__ void add_residual(T* hidden, const T* delta, std::size_t count) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        hidden[i] = static_cast<T>(static_cast<float>(hidden[i]) + static_cast<float>(delta[i]));
    }
}

}  // namespace

void qwen_rotary_tables(void* cosine, void* sine, std::size_t tokens, std::size_t width,
                        std::size_t start, float theta, DType dtype, cudaStream_t stream) {
    const auto count = tokens * width;
    const auto blocks = element_blocks(count);
    switch (dtype) {
        case DType::Float32:
            rotary_tables<<<blocks, threads, 0, stream>>>(
                static_cast<float*>(cosine), static_cast<float*>(sine), count, width, start, theta);
            break;
        case DType::Float16:
            rotary_tables<<<blocks, threads, 0, stream>>>(
                static_cast<__half*>(cosine), static_cast<__half*>(sine), count, width, start, theta);
            break;
        case DType::BFloat16:
            rotary_tables<<<blocks, threads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(cosine), static_cast<__nv_bfloat16*>(sine),
                count, width, start, theta);
            break;
        default:
            throw std::invalid_argument("Qwen rotary tables require FP32, FP16 or BF16");
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void qwen_pack_projection(const float* input, const void* bias, void* output, std::size_t tokens,
                           std::size_t heads, std::size_t width, DType dtype, cudaStream_t stream) {
    const auto count = tokens * heads * width;
    const auto blocks = element_blocks(count);
    switch (dtype) {
        case DType::Float32:
            pack_projection<<<blocks, threads, 0, stream>>>(
                input, static_cast<const float*>(bias), static_cast<float*>(output), count, tokens, heads, width);
            break;
        case DType::Float16:
            pack_projection<<<blocks, threads, 0, stream>>>(
                input, static_cast<const __half*>(bias), static_cast<__half*>(output), count, tokens, heads, width);
            break;
        case DType::BFloat16:
            pack_projection<<<blocks, threads, 0, stream>>>(
                input, static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(output),
                count, tokens, heads, width);
            break;
        default:
            throw std::invalid_argument("Qwen projection packing requires FP32, FP16 or BF16");
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void qwen_unpack_attention(const void* input, void* output, std::size_t tokens, std::size_t heads,
                            std::size_t width, DType dtype, cudaStream_t stream) {
    const auto count = tokens * heads * width;
    const auto blocks = element_blocks(count);
    switch (dtype) {
        case DType::Float32:
            unpack_attention<<<blocks, threads, 0, stream>>>(
                static_cast<const float*>(input), static_cast<float*>(output), count, tokens, heads, width);
            break;
        case DType::Float16:
            unpack_attention<<<blocks, threads, 0, stream>>>(
                static_cast<const __half*>(input), static_cast<__half*>(output), count, tokens, heads, width);
            break;
        case DType::BFloat16:
            unpack_attention<<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output),
                count, tokens, heads, width);
            break;
        default:
            throw std::invalid_argument("Qwen attention unpacking requires FP32, FP16 or BF16");
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void qwen_add_residual(void* hidden, const void* delta, std::size_t count, DType dtype, cudaStream_t stream) {
    const auto blocks = element_blocks(count);
    switch (dtype) {
        case DType::Float32:
            add_residual<<<blocks, threads, 0, stream>>>(
                static_cast<float*>(hidden), static_cast<const float*>(delta), count);
            break;
        case DType::Float16:
            add_residual<<<blocks, threads, 0, stream>>>(
                static_cast<__half*>(hidden), static_cast<const __half*>(delta), count);
            break;
        case DType::BFloat16:
            add_residual<<<blocks, threads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(delta), count);
            break;
        default:
            throw std::invalid_argument("Qwen residual addition requires FP32, FP16 or BF16");
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

template <typename Storage>
__global__ void append_cache(const Storage* key, const Storage* value, Storage* cached_key, Storage* cached_value,
                             std::size_t count, std::size_t tokens, std::size_t width, std::size_t capacity,
                             std::size_t start, const std::int32_t* block_table, std::size_t block_size) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto head = i / width / tokens;
        const auto position = physical_kv_position(start + i / width % tokens, block_table, block_size);
        const auto target = (head * capacity + position) * width + i % width;
        cached_key[target] = key[i];
        cached_value[target] = value[i];
    }
}

void qwen_append_cache(const void* key, const void* value, void* cached_key, void* cached_value, std::size_t heads,
                       std::size_t tokens, std::size_t width, std::size_t start, std::size_t capacity,
                       DType dtype, cudaStream_t stream, const std::int32_t* block_table, std::size_t block_size) {
    const auto count = heads * tokens * width;
    const auto blocks = element_blocks(count);
    switch (dtype) {
        case DType::Float32:
            append_cache<<<blocks, threads, 0, stream>>>(
                static_cast<const std::uint32_t*>(key), static_cast<const std::uint32_t*>(value),
                static_cast<std::uint32_t*>(cached_key), static_cast<std::uint32_t*>(cached_value),
                count, tokens, width, capacity, start, block_table, block_size);
            break;
        case DType::Float16:
        case DType::BFloat16:
            append_cache<<<blocks, threads, 0, stream>>>(
                static_cast<const std::uint16_t*>(key), static_cast<const std::uint16_t*>(value),
                static_cast<std::uint16_t*>(cached_key), static_cast<std::uint16_t*>(cached_value),
                count, tokens, width, capacity, start, block_table, block_size);
            break;
        default:
            throw std::invalid_argument("Qwen cache append requires FP32, FP16 or BF16");
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nanoinfer::detail
