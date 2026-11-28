#include "reduction_launcher.hpp"

#include "cuda_device_guard.hpp"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nanoinfer {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned warp_width = 32;
constexpr unsigned warps = threads / warp_width;
constexpr std::size_t max_blocks = 65535;

template <ReductionKind kind>
__device__ float identity() {
    if constexpr (kind == ReductionKind::Sum) {
        return 0.0f;
    } else {
        return -CUDART_INF_F;
    }
}

template <ReductionKind kind>
__device__ float combine(float left, float right) {
    if constexpr (kind == ReductionKind::Sum) {
        return left + right;
    } else {
        return isnan(left) || isnan(right) ? CUDART_NAN_F : fmaxf(left, right);
    }
}

template <ReductionKind kind>
__device__ float reduce_warp(float value) {
    for (unsigned offset = warp_width / 2; offset > 0; offset /= 2) {
        value = combine<kind>(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

template <ReductionKind kind, ReductionAlgorithm algorithm>
__device__ float reduce_block(float value, float* partials) {
    const unsigned thread = threadIdx.x;
    if constexpr (algorithm == ReductionAlgorithm::SharedMemory) {
        partials[thread] = value;
        __syncthreads();
        for (unsigned stride = threads / 2; stride > 0; stride /= 2) {
            if (thread < stride) {
                partials[thread] = combine<kind>(partials[thread], partials[thread + stride]);
            }
            __syncthreads();
        }
        return partials[0];
    } else {
        const unsigned lane = thread % warp_width;
        value = reduce_warp<kind>(value);
        if (lane == 0) {
            partials[thread / warp_width] = value;
        }
        __syncthreads();

        if (thread < warp_width) {
            const float partial = thread < warps ? partials[thread] : identity<kind>();
            value = reduce_warp<kind>(partial);
        }
        return value;
    }
}

__device__ float as_float(float value) { return value; }
__device__ float as_float(__half value) { return __half2float(value); }

template <typename Input, ReductionKind kind, ReductionAlgorithm algorithm>
__global__ void reduce_rows(const Input* input, float* output, std::size_t rows, std::size_t width) {
    __shared__ float partials[algorithm == ReductionAlgorithm::SharedMemory ? threads : warps];
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const Input* row_input = input + row * width;
        float value = identity<kind>();
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            value = combine<kind>(value, as_float(row_input[col]));
        }

        const float result = reduce_block<kind, algorithm>(value, partials);
        if (threadIdx.x == 0) {
            output[row] = result;
        }
        // Some blocks reduce several rows. Finish using partials before reusing them.
        __syncthreads();
    }
}

template <typename Input, ReductionKind kind>
void dispatch_algorithm(const void* input, float* output, std::size_t rows, std::size_t width,
                        ReductionAlgorithm algorithm, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>(std::min(rows, max_blocks));
    const auto* values = static_cast<const Input*>(input);
    if (algorithm == ReductionAlgorithm::SharedMemory) {
        reduce_rows<Input, kind, ReductionAlgorithm::SharedMemory><<<blocks, threads, 0, stream>>>(values, output, rows, width);
    } else {
        reduce_rows<Input, kind, ReductionAlgorithm::WarpShuffle><<<blocks, threads, 0, stream>>>(values, output, rows, width);
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

template <typename Input>
void dispatch_kind(const void* input, float* output, std::size_t rows, std::size_t width,
                   ReductionKind kind, ReductionAlgorithm algorithm, cudaStream_t stream) {
    if (kind == ReductionKind::Sum) {
        dispatch_algorithm<Input, ReductionKind::Sum>(input, output, rows, width, algorithm, stream);
    } else {
        dispatch_algorithm<Input, ReductionKind::Max>(input, output, rows, width, algorithm, stream);
    }
}

}  // namespace

void detail::launch_reduction(const void* input, float* output, std::size_t rows, std::size_t width,
                              int element_bytes, ReductionKind kind, ReductionAlgorithm algorithm,
                              Device device, cudaStream_t stream) {
    if (!device.is_cuda() || (element_bytes != 2 && element_bytes != 4)) {
        throw std::invalid_argument("Reduction requires CUDA FP32 or FP16 input");
    }
    if (kind != ReductionKind::Sum && kind != ReductionKind::Max) {
        throw std::invalid_argument("Unsupported reduction kind");
    }
    if (algorithm != ReductionAlgorithm::SharedMemory && algorithm != ReductionAlgorithm::WarpShuffle) {
        throw std::invalid_argument("Unsupported reduction algorithm");
    }
    if (kind == ReductionKind::Max && width == 0) {
        throw std::invalid_argument("Max requires a nonempty last dimension");
    }
    if (rows == 0) {
        return;
    }
    if (output == nullptr || (width != 0 && (input == nullptr || input == output))) {
        throw std::invalid_argument("Reduction requires valid, distinct CUDA buffers");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        width > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(element_bytes) / rows) {
        throw std::overflow_error("Reduction buffer size exceeds size_t");
    }

    const CudaDeviceGuard guard(device);
    if (width == 0) {
        NANOINFER_CUDA_CHECK(cudaMemsetAsync(output, 0, rows * sizeof(float), stream));
    } else if (element_bytes == sizeof(float)) {
        dispatch_kind<float>(input, output, rows, width, kind, algorithm, stream);
    } else {
        dispatch_kind<__half>(input, output, rows, width, kind, algorithm, stream);
    }
}

Shape reduction_output_shape(const Shape& input) {
    if (input.rank() == 0) {
        throw std::invalid_argument("Reduction requires an input of rank at least one");
    }
    auto extents = input.extents();
    extents.pop_back();
    return Shape(std::move(extents));
}

void reduce_last(const Tensor& input, Tensor& output, ReductionKind kind, const Stream& stream,
                 ReductionAlgorithm algorithm) {
    if (input.device() != stream.device() || output.device() != stream.device()) {
        throw std::invalid_argument("Reduction tensors and stream must use the same CUDA device");
    }
    if (input.dtype() != DType::Float32 && input.dtype() != DType::Float16) {
        throw std::invalid_argument("Reduction requires CUDA FP32 or FP16 input");
    }
    if (output.dtype() != DType::Float32 || output.shape() != reduction_output_shape(input.shape())) {
        throw std::invalid_argument("Reduction output must be FP32 with the last dimension removed");
    }

    detail::launch_reduction(input.data(), static_cast<float*>(output.data()), output.shape().element_count(),
                             input.shape().extents().back(), static_cast<int>(dtype_size(input.dtype())),
                             kind, algorithm, stream.device(), stream.native_handle());
}

}  // namespace nanoinfer
