#include "attention_launcher.hpp"

#include "cuda_device_guard.hpp"
#include "kv_block_mapping.cuh"
#include "operator_checks.hpp"
#include "reduction_block.cuh"
#include "softmax_launcher.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>

namespace nanoinfer {
namespace {

using detail::AttentionDimensions;
using detail::reduction_threads;
using detail::reduction_warps;
using detail::warp_width;

unsigned blocks_for(std::size_t count, unsigned items_per_block) {
    return static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / items_per_block, 65535));
}

__device__ std::size_t kv_base(std::size_t row, AttentionDimensions dims, std::size_t head_group) {
    const auto query_head_index = row / dims.queries;
    const auto batch = query_head_index / dims.query_heads;
    const auto kv_head = (query_head_index % dims.query_heads) / head_group;
    return (batch * dims.kv_heads + kv_head) * dims.key_stride * dims.width;
}

template <typename Value>
__global__ void causal_scores(const Value* query, const Value* key, Value* scores, std::size_t count,
                              AttentionDimensions dims, std::size_t head_group, float scale) {
    const unsigned lane = threadIdx.x % warp_width;
    const std::size_t start = blockIdx.x * reduction_warps + threadIdx.x / warp_width;
    const std::size_t step = gridDim.x * reduction_warps;
    for (std::size_t i = start; i < count; i += step) {
        const auto row = i / dims.keys;
        const auto key_index = i % dims.keys;
        if (key_index > dims.query_start + row % dims.queries) {
            if (lane == 0) {
                scores[i] = static_cast<Value>(-CUDART_INF_F);
            }
            continue;
        }
        const auto* q = query + row * dims.width;
        const auto physical = detail::physical_kv_position(key_index, dims.block_table, dims.block_size);
        const auto* k = key + kv_base(row, dims, head_group) + physical * dims.width;
        float dot = 0.0f;
        for (std::size_t d = lane; d < dims.width; d += warp_width) {
            dot = fmaf(static_cast<float>(q[d]), static_cast<float>(k[d]), dot);
        }
        dot = detail::reduce_warp<ReductionKind::Sum>(dot);
        if (lane == 0) {
            const auto rounded_dot = static_cast<Value>(dot);
            scores[i] = static_cast<Value>(static_cast<float>(rounded_dot) * scale);
        }
    }
}

template <typename Value>
__global__ void weighted_values(const Value* probabilities, const Value* value, Value* output,
                                 std::size_t count, AttentionDimensions dims, std::size_t head_group) {
    const std::size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t step = gridDim.x * blockDim.x;
    for (std::size_t i = start; i < count; i += step) {
        const auto row = i / dims.width;
        const auto col = i % dims.width;
        const auto* p = probabilities + row * dims.keys;
        const auto* v = value + kv_base(row, dims, head_group) + col;
        float sum = 0.0f;
        for (std::size_t key = 0; key < dims.keys; ++key) {
            const auto physical = detail::physical_kv_position(key, dims.block_table, dims.block_size);
            sum = fmaf(static_cast<float>(p[key]), static_cast<float>(v[physical * dims.width]), sum);
        }
        output[i] = static_cast<Value>(sum);
    }
}

template <typename Value>
void dispatch_attention(const void* query, const void* key, const void* value, void* scores, void* probabilities,
                        void* output, AttentionDimensions dims, std::size_t rows, DType dtype, Device device,
                        cudaStream_t stream) {
    const auto score_count = rows * dims.keys;
    const auto output_count = rows * dims.width;
    const auto head_group = dims.query_heads / dims.kv_heads;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dims.width)));
    causal_scores<<<blocks_for(score_count, reduction_warps), reduction_threads, 0, stream>>>(
        static_cast<const Value*>(query), static_cast<const Value*>(key), static_cast<Value*>(scores),
        score_count, dims, head_group, scale);
    NANOINFER_CUDA_CHECK(cudaGetLastError());

    detail::launch_softmax(scores, probabilities, rows, dims.keys, dtype, device, stream);

    weighted_values<<<blocks_for(output_count, reduction_threads), reduction_threads, 0, stream>>>(
        static_cast<const Value*>(probabilities), static_cast<const Value*>(value), static_cast<Value*>(output),
        output_count, dims, head_group);
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void detail::launch_attention(const void* query, const void* key, const void* value, void* scores,
                              void* probabilities, void* output, AttentionDimensions dims, DType dtype,
                              Device device, cudaStream_t stream) {
    check_float_device(device, dtype);
    const auto element_bytes = static_cast<int>(dtype_size(dtype));
    if (dims.kv_heads == 0 || dims.query_heads == 0 || dims.query_heads % dims.kv_heads != 0 || dims.width == 0) {
        throw std::invalid_argument("Attention requires positive compatible head counts and head width");
    }
    if (dims.query_start > dims.keys || dims.queries > dims.keys - dims.query_start) {
        throw std::invalid_argument("Attention query positions must fit within the key sequence");
    }
    if (dims.key_stride == 0) {
        dims.key_stride = dims.keys;
    }
    if (dims.key_stride < dims.keys) {
        throw std::invalid_argument("Attention key stride is shorter than the visible key sequence");
    }
    if (dims.block_table != nullptr && (dims.batch != 1 || dims.block_size == 0 ||
        dims.key_stride % dims.block_size != 0)) {
        throw std::invalid_argument("Paged attention requires one request and a valid block stride");
    }
    if (dims.batch == 0 || dims.queries == 0) {
        return;
    }
    check_output(scores, {query, key, value});
    check_output(probabilities, {query, key, value, scores});
    check_output(output, {query, key, value, scores, probabilities});
    const auto rows = checked_product(checked_product(dims.batch, dims.query_heads), dims.queries);
    checked_product(checked_product(rows, dims.keys), element_bytes);
    checked_product(checked_product(rows, dims.width), element_bytes);
    const auto kv_rows = checked_product(checked_product(dims.batch, dims.kv_heads), dims.key_stride);
    checked_product(checked_product(kv_rows, dims.width), element_bytes);

    const CudaDeviceGuard guard(device);
    switch (dtype) {
        case DType::Float32:
            dispatch_attention<float>(query, key, value, scores, probabilities, output, dims, rows, dtype, device, stream);
            break;
        case DType::Float16:
            dispatch_attention<__half>(query, key, value, scores, probabilities, output, dims, rows, dtype, device, stream);
            break;
        case DType::BFloat16:
            dispatch_attention<__nv_bfloat16>(
                query, key, value, scores, probabilities, output, dims, rows, dtype, device, stream);
            break;
    }
}

void gqa_attention(const Tensor& query, const Tensor& key, const Tensor& value, std::size_t query_start,
                   Tensor& scores, Tensor& probabilities, Tensor& output, const Stream& stream) {
    detail::check_tensors(query, {&key, &value, &scores, &probabilities, &output}, stream.device());
    if (query.shape().rank() != 4 || key.shape().rank() != 4 ||
        key.shape() != value.shape() || query.shape() != output.shape()) {
        throw std::invalid_argument("Attention requires rank-four query and key tensors with matching output and value");
    }
    const auto& q = query.shape().extents();
    const auto& k = key.shape().extents();
    if (q[0] != k[0] || q[3] != k[3]) {
        throw std::invalid_argument("Attention query and key must share batch and head width");
    }
    const Shape workspace{q[0], q[1], q[2], k[2]};
    if (scores.shape() != workspace || probabilities.shape() != workspace) {
        throw std::invalid_argument("Attention scratch must have shape [batch, query_heads, queries, keys]");
    }
    detail::launch_attention(query.data(), key.data(), value.data(), scores.data(), probabilities.data(), output.data(),
                             {q[0], q[1], k[1], q[2], k[2], q[3], query_start},
                             query.dtype(), stream.device(), stream.native_handle());
}

}  // namespace nanoinfer
