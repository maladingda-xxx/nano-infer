#include "softmax_launcher.hpp"

#include "cuda_device_guard.hpp"
#include "reduction_block.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace nanoinfer {
namespace {

constexpr std::size_t max_blocks = 65535;

template <typename Value>
__global__ void softmax_rows(const Value* input, Value* output, std::size_t rows, std::size_t width) {
    __shared__ float partials[detail::reduction_warps];
    __shared__ float row_maximum;
    __shared__ float row_sum;

    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const Value* row_input = input + row * width;
        Value* row_output = output + row * width;
        float maximum = detail::reduction_identity<ReductionKind::Max>();
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            maximum = detail::reduction_combine<ReductionKind::Max>(maximum, static_cast<float>(row_input[col]));
        }
        maximum = detail::reduce_block_warps<ReductionKind::Max>(maximum, partials);
        if (threadIdx.x == 0) {
            row_maximum = maximum;
        }
        __syncthreads();
        maximum = row_maximum;

        float sum = 0.0f;
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            sum += expf(static_cast<float>(row_input[col]) - maximum);
        }
        sum = detail::reduce_block_warps<ReductionKind::Sum>(sum, partials);
        if (threadIdx.x == 0) {
            row_sum = sum;
        }
        __syncthreads();

        const float normalizer = row_sum;
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            const float numerator = expf(static_cast<float>(row_input[col]) - maximum);
            row_output[col] = static_cast<Value>(numerator / normalizer);
        }
        // All threads finish reading the shared row statistics before the next row.
        __syncthreads();
    }
}

}  // namespace

void detail::launch_softmax(const void* input, void* output, std::size_t rows, std::size_t width,
                            DType dtype, Device device, cudaStream_t stream) {
    if (!device.is_cuda() ||
        (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16)) {
        throw std::invalid_argument("Softmax requires CUDA FP32, FP16 or BF16 input");
    }
    if (rows == 0 || width == 0) {
        return;
    }
    if (input == nullptr || output == nullptr || input == output) {
        throw std::invalid_argument("Softmax requires valid, distinct CUDA buffers");
    }
    const auto element_bytes = dtype_size(dtype);
    if (width > std::numeric_limits<std::size_t>::max() / element_bytes / rows) {
        throw std::overflow_error("Softmax buffer size exceeds size_t");
    }

    const CudaDeviceGuard guard(device);
    const auto blocks = static_cast<unsigned>(std::min(rows, max_blocks));
    switch (dtype) {
        case DType::Float32:
            softmax_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const float*>(input), static_cast<float*>(output), rows, width);
            break;
        case DType::Float16:
            softmax_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __half*>(input), static_cast<__half*>(output), rows, width);
            break;
        case DType::BFloat16:
            softmax_rows<<<blocks, reduction_threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), rows, width);
            break;
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

void softmax_last(const Tensor& input, Tensor& output, const Stream& stream) {
    if (input.device() != stream.device() || output.device() != stream.device()) {
        throw std::invalid_argument("Softmax tensors and stream must use the same CUDA device");
    }
    if (input.dtype() != DType::Float32 && input.dtype() != DType::Float16 && input.dtype() != DType::BFloat16) {
        throw std::invalid_argument("Softmax requires CUDA FP32, FP16 or BF16 input");
    }
    if (input.shape().rank() == 0 || output.shape() != input.shape() || output.dtype() != input.dtype()) {
        throw std::invalid_argument("Softmax expects matching shapes of rank at least one and matching dtypes");
    }
    const auto width = input.shape().extents().back();
    const auto rows = width == 0 ? 0 : input.shape().element_count() / width;
    detail::launch_softmax(input.data(), output.data(), rows, width, input.dtype(),
                           stream.device(), stream.native_handle());
}

}  // namespace nanoinfer
