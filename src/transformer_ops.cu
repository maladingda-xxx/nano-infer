#include "transformer_launcher.hpp"

#include "cuda_device_guard.hpp"
#include "operator_checks.hpp"
#include "reduction_block.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace nanoinfer {
namespace {

using detail::reduction_threads;
constexpr std::size_t max_blocks = 65535;

unsigned row_blocks(std::size_t rows) {
    return static_cast<unsigned>(std::min(rows, max_blocks));
}

unsigned element_blocks(std::size_t count) {
    return row_blocks(1 + (count - 1) / reduction_threads);
}

template <typename Value>
__global__ void normalize_rows(const Value* input, const Value* weight, Value* output,
                               std::size_t rows, std::size_t width, float epsilon) {
    __shared__ float partials[detail::reduction_warps];
    __shared__ float row_scale;
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const Value* row_input = input + row * width;
        Value* row_output = output + row * width;
        float sum = 0.0f;
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            const float value = static_cast<float>(row_input[col]);
            sum += __fmul_rn(value, value);
        }
        sum = detail::reduce_block_warps<ReductionKind::Sum>(sum, partials);
        if (threadIdx.x == 0) {
            row_scale = rsqrtf(sum / static_cast<float>(width) + epsilon);
        }
        __syncthreads();
        const float scale = row_scale;
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            const auto normalized = static_cast<Value>(static_cast<float>(row_input[col]) * scale);
            row_output[col] = static_cast<Value>(static_cast<float>(normalized) * static_cast<float>(weight[col]));
        }
        __syncthreads();
    }
}

template <typename Value>
__global__ void rotate_elements(const Value* input, const Value* cosine, const Value* sine, Value* output,
                                std::size_t count, std::size_t length, std::size_t width) {
    const std::size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t step = blockDim.x * gridDim.x;
    const std::size_t half = width / 2;
    const std::size_t table_size = length * width;
    for (std::size_t index = start; index < count; index += step) {
        const bool first = index % width < half;
        const float other = static_cast<float>(input[first ? index + half : index - half]);
        const float rotated = first ? -other : other;
        const auto table_index = index % table_size;
        const auto a = static_cast<Value>(__fmul_rn(static_cast<float>(input[index]),
                                                     static_cast<float>(cosine[table_index])));
        const auto b = static_cast<Value>(__fmul_rn(rotated, static_cast<float>(sine[table_index])));
        output[index] = static_cast<Value>(static_cast<float>(a) + static_cast<float>(b));
    }
}

template <typename Value, bool fused>
__global__ void activate_elements(const Value* input, const Value* up, Value* output, std::size_t count) {
    const std::size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t step = gridDim.x * blockDim.x;
    for (std::size_t index = start; index < count; index += step) {
        const float value = static_cast<float>(input[index]);
        const auto activated = static_cast<Value>(value / (1.0f + expf(-value)));
        if constexpr (fused) {
            output[index] = static_cast<Value>(static_cast<float>(activated) * static_cast<float>(up[index]));
        } else {
            output[index] = activated;
        }
    }
}

struct Candidate {
    float value;
    std::int64_t index;
};

__device__ Candidate best(Candidate a, Candidate b) {
    const bool a_nan = isnan(a.value);
    const bool b_nan = isnan(b.value);
    if (a_nan != b_nan) {
        return a_nan ? a : b;
    }
    if (!a_nan && a.value != b.value) {
        return a.value > b.value ? a : b;
    }
    return a.index < b.index ? a : b;
}

template <typename Value>
__global__ void argmax_rows(const Value* input, std::int64_t* output, std::size_t rows, std::size_t width) {
    __shared__ Candidate partials[reduction_threads];
    const unsigned thread = threadIdx.x;
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        Candidate result{-CUDART_INF_F, INT64_MAX};
        for (std::size_t col = thread; col < width; col += blockDim.x) {
            result = best(result, {static_cast<float>(input[row * width + col]), static_cast<std::int64_t>(col)});
        }
        partials[thread] = result;
        __syncthreads();
        for (unsigned stride = reduction_threads / 2; stride > 0; stride /= 2) {
            if (thread < stride) {
                partials[thread] = best(partials[thread], partials[thread + stride]);
            }
            __syncthreads();
        }
        if (thread == 0) {
            output[row] = partials[0].index;
        }
        __syncthreads();
    }
}

template <typename Value>
void dispatch_activation(const void* input, const void* up, void* output, std::size_t count, bool fused,
                         cudaStream_t stream) {
    const auto* values = static_cast<const Value*>(input);
    auto* result = static_cast<Value*>(output);
    const auto blocks = element_blocks(count);
    if (fused) {
        activate_elements<Value, true><<<blocks, reduction_threads, 0, stream>>>(
            values, static_cast<const Value*>(up), result, count);
    } else {
        activate_elements<Value, false><<<blocks, reduction_threads, 0, stream>>>(values, nullptr, result, count);
    }
}

}  // namespace

void detail::launch_rms_norm(const void* input, const void* weight, void* output, std::size_t rows,
                             std::size_t width, float epsilon, DType dtype, Device device, cudaStream_t stream) {
    check_float_device(device, dtype);
    if (width == 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("RMSNorm requires positive width and positive finite epsilon");
    }
    if (rows == 0) {
        return;
    }
    const auto element_bytes = static_cast<int>(dtype_size(dtype));
    check_output(output, {input, weight});
    checked_product(checked_product(rows, width), element_bytes);
    const CudaDeviceGuard guard(device);
    const auto blocks = row_blocks(rows);
    switch (dtype) {
        case DType::Float32:
            normalize_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const float*>(input), static_cast<const float*>(weight), static_cast<float*>(output),
                rows, width, epsilon);
            break;
        case DType::Float16:
            normalize_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __half*>(input), static_cast<const __half*>(weight), static_cast<__half*>(output),
                rows, width, epsilon);
            break;
        case DType::BFloat16:
            normalize_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input), static_cast<const __nv_bfloat16*>(weight),
                static_cast<__nv_bfloat16*>(output), rows, width, epsilon);
            break;
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void detail::launch_rope(const void* input, const void* cosine, const void* sine, void* output, std::size_t count,
                         std::size_t length, std::size_t width, DType dtype, Device device, cudaStream_t stream) {
    check_float_device(device, dtype);
    if (width == 0 || width % 2 != 0) {
        throw std::invalid_argument("RoPE requires a positive even head dimension");
    }
    if (count == 0) {
        return;
    }
    const auto table_size = checked_product(length, width);
    if (table_size == 0 || count % table_size != 0) {
        throw std::invalid_argument("RoPE input must contain complete tables of positions");
    }
    const auto element_bytes = static_cast<int>(dtype_size(dtype));
    check_output(output, {input, cosine, sine});
    checked_product(count, element_bytes);
    const CudaDeviceGuard guard(device);
    const auto blocks = element_blocks(count);
    switch (dtype) {
        case DType::Float32:
            rotate_elements<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const float*>(input), static_cast<const float*>(cosine), static_cast<const float*>(sine),
                static_cast<float*>(output), count, length, width);
            break;
        case DType::Float16:
            rotate_elements<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __half*>(input), static_cast<const __half*>(cosine), static_cast<const __half*>(sine),
                static_cast<__half*>(output), count, length, width);
            break;
        case DType::BFloat16:
            rotate_elements<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input), static_cast<const __nv_bfloat16*>(cosine),
                static_cast<const __nv_bfloat16*>(sine), static_cast<__nv_bfloat16*>(output), count, length, width);
            break;
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void detail::launch_activation(const void* input, const void* up, void* output, std::size_t count, bool fused,
                               DType dtype, Device device, cudaStream_t stream) {
    check_float_device(device, dtype);
    if (count == 0) {
        return;
    }
    const auto element_bytes = static_cast<int>(dtype_size(dtype));
    check_output(output, {input});
    if (fused) {
        check_output(output, {up});
    }
    checked_product(count, element_bytes);
    const CudaDeviceGuard guard(device);
    switch (dtype) {
        case DType::Float32:
            dispatch_activation<float>(input, up, output, count, fused, stream);
            break;
        case DType::Float16:
            dispatch_activation<__half>(input, up, output, count, fused, stream);
            break;
        case DType::BFloat16:
            dispatch_activation<__nv_bfloat16>(input, up, output, count, fused, stream);
            break;
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void detail::launch_argmax(const void* input, std::int64_t* output, std::size_t rows, std::size_t width,
                           DType dtype, Device device, cudaStream_t stream) {
    check_float_device(device, dtype);
    if (width == 0 || width > static_cast<std::size_t>(INT64_MAX)) {
        throw std::invalid_argument("Argmax requires a positive last dimension that fits INT64");
    }
    if (rows == 0) {
        return;
    }
    const auto element_bytes = static_cast<int>(dtype_size(dtype));
    check_output(output, {input});
    checked_product(checked_product(rows, width), element_bytes);
    checked_product(rows, sizeof(std::int64_t));
    const CudaDeviceGuard guard(device);
    const auto blocks = row_blocks(rows);
    switch (dtype) {
        case DType::Float32:
            argmax_rows<<<blocks, reduction_threads, 0, stream>>>(static_cast<const float*>(input), output, rows, width);
            break;
        case DType::Float16:
            argmax_rows<<<blocks, reduction_threads, 0, stream>>>(static_cast<const __half*>(input), output, rows, width);
            break;
        case DType::BFloat16:
            argmax_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input), output, rows, width);
            break;
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void rms_norm(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output, const Stream& stream) {
    detail::check_tensors(input, {&weight, &output}, stream.device());
    if (input.shape().rank() == 0 || output.shape() != input.shape()) {
        throw std::invalid_argument("RMSNorm requires a matching output of rank at least one");
    }
    const auto width = input.shape().extents().back();
    if (weight.shape() != Shape{width} || width == 0) {
        throw std::invalid_argument("RMSNorm requires a weight vector matching the positive input width");
    }
    detail::launch_rms_norm(input.data(), weight.data(), output.data(), input.shape().element_count() / width,
                            width, epsilon, input.dtype(), stream.device(), stream.native_handle());
}

void apply_rope(const Tensor& input, const Tensor& cosine, const Tensor& sine, Tensor& output, const Stream& stream) {
    detail::check_tensors(input, {&cosine, &sine, &output}, stream.device());
    const auto rank = input.shape().rank();
    if (rank < 2 || output.shape() != input.shape()) {
        throw std::invalid_argument("RoPE requires a matching output of rank at least two");
    }
    const auto width = input.shape().extents().back();
    const auto length = input.shape().extents()[rank - 2];
    const Shape table_shape{length, width};
    if (cosine.shape() != table_shape || sine.shape() != table_shape) {
        throw std::invalid_argument("RoPE tables must match the last two input dimensions");
    }
    detail::launch_rope(input.data(), cosine.data(), sine.data(), output.data(), input.shape().element_count(),
                        length, width, input.dtype(), stream.device(), stream.native_handle());
}

void silu(const Tensor& input, Tensor& output, const Stream& stream) {
    detail::check_tensors(input, {&output}, stream.device());
    if (output.shape() != input.shape()) {
        throw std::invalid_argument("SiLU output must match the input shape");
    }
    detail::launch_activation(input.data(), nullptr, output.data(), input.shape().element_count(), false,
                              input.dtype(), stream.device(), stream.native_handle());
}

void swiglu(const Tensor& gate, const Tensor& up, Tensor& output, const Stream& stream) {
    detail::check_tensors(gate, {&up, &output}, stream.device());
    if (gate.shape() != up.shape() || gate.shape() != output.shape()) {
        throw std::invalid_argument("SwiGLU gate, up and output shapes must match");
    }
    detail::launch_activation(gate.data(), up.data(), output.data(), gate.shape().element_count(), true,
                              gate.dtype(), stream.device(), stream.native_handle());
}

void argmax_last(const Tensor& input, Tensor& output, const Stream& stream) {
    detail::check_tensors(input, {}, stream.device());
    if (output.device() != stream.device() || output.dtype() != DType::Int64 ||
        output.shape() != reduction_output_shape(input.shape())) {
        throw std::invalid_argument("Argmax output must be INT64 on the input device with the last dimension removed");
    }
    detail::launch_argmax(input.data(), static_cast<std::int64_t*>(output.data()), output.shape().element_count(),
                          input.shape().extents().back(), input.dtype(),
                          stream.device(), stream.native_handle());
}

}  // namespace nanoinfer
