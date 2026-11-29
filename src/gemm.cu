#include "gemm_launcher.hpp"

#include "cuda_device_guard.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace nanoinfer {
namespace {

using detail::GemmDimensions;

constexpr unsigned tile = 16;
constexpr std::size_t max_blocks = 65535;

void check_dimensions(GemmDimensions dims) {
    constexpr auto limit = std::numeric_limits<int>::max();
    if (dims.rows > limit || dims.columns > limit || dims.inner > limit) {
        throw std::invalid_argument("GEMM dimensions must fit signed 32-bit integers");
    }
}

constexpr std::size_t tile_count(std::size_t extent) { return (extent + tile - 1) / tile; }

__device__ float as_float(float value) { return value; }
__device__ float as_float(__half value) { return __half2float(value); }

template <typename T, GemmAlgorithm algorithm>
__global__ void gemm_kernel(const T* input, const T* weights, T* output, GemmDimensions dims,
                            std::size_t tiles_x, std::size_t tiles_total) {
    const unsigned x = threadIdx.x;
    const unsigned y = threadIdx.y;
    for (std::size_t index = blockIdx.x; index < tiles_total; index += gridDim.x) {
        const std::size_t col_start = (index % tiles_x) * tile;
        const std::size_t row = (index / tiles_x) * tile + y;
        const std::size_t col = col_start + x;
        const bool in_output = row < dims.rows && col < dims.columns;
        float sum = 0.0f;

        if constexpr (algorithm == GemmAlgorithm::Naive) {
            if (in_output) {
                for (std::size_t p = 0; p < dims.inner; ++p) {
                    sum = fmaf(as_float(input[row * dims.inner + p]), as_float(weights[col * dims.inner + p]), sum);
                }
            }
        } else {
            __shared__ float input_tile[tile][tile];
            // Column-changing lanes read different weight rows during the dot product.
            __shared__ float weight_tile[tile][tile + 1];
            const std::size_t weight_row = col_start + y;
            for (std::size_t base = 0; base < dims.inner; base += tile) {
                const std::size_t p = base + x;
                input_tile[y][x] = row < dims.rows && p < dims.inner ? as_float(input[row * dims.inner + p]) : 0.0f;
                weight_tile[y][x] = weight_row < dims.columns && p < dims.inner
                    ? as_float(weights[weight_row * dims.inner + p]) : 0.0f;
                __syncthreads();

                for (unsigned k = 0; k < tile; ++k) {
                    sum = fmaf(input_tile[y][k], weight_tile[x][k], sum);
                }
                __syncthreads();
            }
        }

        if (in_output) {
            if constexpr (std::is_same_v<T, __half>) {
                output[row * dims.columns + col] = __float2half_rn(sum);
            } else {
                output[row * dims.columns + col] = sum;
            }
        }
    }
}

template <typename T>
void dispatch(const void* input, const void* weights, void* output, GemmDimensions dims,
              GemmAlgorithm algorithm, cudaStream_t stream) {
    const std::size_t tiles_x = tile_count(dims.columns);
    const std::size_t tiles_total = tiles_x * tile_count(dims.rows);
    const auto blocks = static_cast<unsigned>(std::min(tiles_total, max_blocks));
    const dim3 threads(tile, tile);
    const auto* x = static_cast<const T*>(input);
    const auto* w = static_cast<const T*>(weights);
    auto* y = static_cast<T*>(output);
    if (algorithm == GemmAlgorithm::Naive) {
        gemm_kernel<T, GemmAlgorithm::Naive><<<blocks, threads, 0, stream>>>(x, w, y, dims, tiles_x, tiles_total);
    } else {
        gemm_kernel<T, GemmAlgorithm::Tiled><<<blocks, threads, 0, stream>>>(x, w, y, dims, tiles_x, tiles_total);
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

Shape gemm_output_shape(const Shape& input, const Shape& weights) {
    if (input.rank() != 2 || weights.rank() != 2 || input.extents()[1] != weights.extents()[1]) {
        throw std::invalid_argument("GEMM expects input [M, K] and weights [N, K] with matching K");
    }
    const GemmDimensions dims{input.extents()[0], weights.extents()[0], input.extents()[1]};
    check_dimensions(dims);
    return Shape{dims.rows, dims.columns};
}

GemmDimensions detail::check_gemm_tensors(const Tensor& input, const Tensor& weights, const Tensor& output, Device device) {
    if (!device.is_cuda() || input.device() != device || weights.device() != device || output.device() != device) {
        throw std::invalid_argument("GEMM tensors and stream must use the same CUDA device");
    }
    if ((input.dtype() != DType::Float32 && input.dtype() != DType::Float16 &&
         input.dtype() != DType::BFloat16) ||
        weights.dtype() != input.dtype() || output.dtype() != input.dtype()) {
        throw std::invalid_argument("GEMM tensors must have the same FP32, FP16 or BF16 dtype");
    }
    if (output.shape() != gemm_output_shape(input.shape(), weights.shape())) {
        throw std::invalid_argument("GEMM output must have shape [M, N]");
    }
    return {input.shape().extents()[0], weights.shape().extents()[0], input.shape().extents()[1]};
}

bool detail::prepare_gemm(const void* input, const void* weights, void* output, GemmDimensions dims,
                          int element_bytes, Device device, cudaStream_t stream) {
    check_dimensions(dims);
    if (!device.is_cuda() || (element_bytes != 2 && element_bytes != 4)) {
        throw std::invalid_argument("GEMM requires CUDA FP32 or FP16 storage");
    }
    if (dims.rows == 0 || dims.columns == 0) {
        return false;
    }
    if (output == nullptr || (dims.inner != 0 &&
        (input == nullptr || weights == nullptr || output == input || output == weights))) {
        throw std::invalid_argument("GEMM requires valid CUDA buffers and distinct output storage");
    }
    if (dims.inner == 0) {
        const CudaDeviceGuard guard(device);
        NANOINFER_CUDA_CHECK(cudaMemsetAsync(output, 0, dims.rows * dims.columns * element_bytes, stream));
        return false;
    }
    return true;
}

void detail::launch_gemm(const void* input, const void* weights, void* output, GemmDimensions dims,
                         int element_bytes, GemmAlgorithm algorithm, Device device, cudaStream_t stream) {
    if (algorithm != GemmAlgorithm::Naive && algorithm != GemmAlgorithm::Tiled) {
        throw std::invalid_argument("Unsupported GEMM algorithm");
    }
    if (!prepare_gemm(input, weights, output, dims, element_bytes, device, stream)) {
        return;
    }

    const CudaDeviceGuard guard(device);
    if (element_bytes == sizeof(float)) {
        dispatch<float>(input, weights, output, dims, algorithm, stream);
    } else {
        dispatch<__half>(input, weights, output, dims, algorithm, stream);
    }
}

void gemm(const Tensor& input, const Tensor& weights, Tensor& output, const Stream& stream, GemmAlgorithm algorithm) {
    const auto dims = detail::check_gemm_tensors(input, weights, output, stream.device());
    if (input.dtype() == DType::BFloat16) {
        throw std::invalid_argument("Custom GEMM requires FP32 or FP16; use the cuBLAS backend for BF16");
    }
    detail::launch_gemm(input.data(), weights.data(), output.data(), dims, static_cast<int>(dtype_size(input.dtype())),
                        algorithm, stream.device(), stream.native_handle());
}

}  // namespace nanoinfer
