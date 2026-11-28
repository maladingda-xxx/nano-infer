#include "nanoinfer/embedding.hpp"

#include "cuda_device_guard.hpp"
#include "embedding_launcher.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nanoinfer {
namespace {

constexpr unsigned threads_per_block = 256;
constexpr std::size_t max_blocks = 65535;

template <typename Element, typename Token>
__global__ void gather_rows(const Element* weights, const Token* tokens, Element* output,
                            std::int32_t* invalid_id, std::size_t vocab, std::size_t width,
                            std::size_t count) {
    for (std::size_t row = blockIdx.x; row < count; row += gridDim.x) {
        const Token token = tokens[row];
        const bool valid = token >= 0 && static_cast<std::size_t>(token) < vocab;
        if (!valid && threadIdx.x == 0) {
            atomicExch(invalid_id, 1);
        }
        const std::size_t destination = row * width;
        const std::size_t source = valid ? static_cast<std::size_t>(token) * width : 0;
        for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
            output[destination + col] = valid ? weights[source + col] : Element{0};
        }
    }
}

template <typename Element>
void dispatch_tokens(const void* weights, const void* tokens, void* output,
                     std::int32_t* invalid_id, std::size_t vocab, std::size_t width,
                     std::size_t count, int token_bytes, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned>(std::min(count, max_blocks));
    const auto* table = static_cast<const Element*>(weights);
    auto* result = static_cast<Element*>(output);
    if (token_bytes == sizeof(std::int64_t)) {
        gather_rows<<<blocks, threads_per_block, 0, stream>>>(
            table, static_cast<const std::int64_t*>(tokens), result, invalid_id, vocab, width, count);
    } else {
        gather_rows<<<blocks, threads_per_block, 0, stream>>>(
            table, static_cast<const std::int32_t*>(tokens), result, invalid_id, vocab, width, count);
    }
    NANOINFER_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void detail::launch_embedding(const void* weights, const void* tokens, void* output,
                              std::int32_t* invalid_id, std::size_t vocab, std::size_t width,
                              std::size_t count, int element_bytes, int token_bytes,
                              Device device, cudaStream_t stream) {
    if (!device.is_cuda() || vocab == 0 || width == 0 || weights == nullptr || invalid_id == nullptr ||
        (count != 0 && (tokens == nullptr || output == nullptr))) {
        throw std::invalid_argument("Embedding requires valid CUDA buffers and a nonempty weight table");
    }
    if ((element_bytes != 2 && element_bytes != 4) || (token_bytes != 4 && token_bytes != 8)) {
        throw std::invalid_argument("Unsupported embedding element or token size");
    }
    if (invalid_id == weights || invalid_id == tokens || invalid_id == output ||
        (count != 0 && (output == weights || output == tokens))) {
        throw std::invalid_argument("Embedding output and status must use distinct storage");
    }

    const CudaDeviceGuard guard(device);
    NANOINFER_CUDA_CHECK(cudaMemsetAsync(invalid_id, 0, sizeof(*invalid_id), stream));
    if (count == 0) {
        return;
    }
    if (element_bytes == 4) {
        dispatch_tokens<std::uint32_t>(weights, tokens, output, invalid_id, vocab, width, count, token_bytes, stream);
    } else {
        dispatch_tokens<std::uint16_t>(weights, tokens, output, invalid_id, vocab, width, count, token_bytes, stream);
    }
}

Shape embedding_output_shape(const Shape& weights, const Shape& tokens) {
    if (weights.rank() != 2 || weights.extents()[0] == 0 || weights.extents()[1] == 0) {
        throw std::invalid_argument("Embedding weights must have shape [vocab, width] with positive dimensions");
    }
    auto extents = tokens.extents();
    extents.push_back(weights.extents()[1]);
    return Shape(std::move(extents));
}

void embedding(const Tensor& weights, const Tensor& tokens, Tensor& output,
               Tensor& invalid_id, const Stream& stream) {
    if (weights.device() != stream.device() || tokens.device() != stream.device() ||
        output.device() != stream.device() || invalid_id.device() != stream.device()) {
        throw std::invalid_argument("Embedding tensors and stream must use the same CUDA device");
    }
    if (weights.dtype() != DType::Float32 && weights.dtype() != DType::Float16 && weights.dtype() != DType::BFloat16) {
        throw std::invalid_argument("Embedding weights must be FP32, FP16 or BF16");
    }
    if (tokens.dtype() != DType::Int32 && tokens.dtype() != DType::Int64) {
        throw std::invalid_argument("Embedding token IDs must be INT32 or INT64");
    }
    if (output.dtype() != weights.dtype() || output.shape() != embedding_output_shape(weights.shape(), tokens.shape())) {
        throw std::invalid_argument("Embedding output shape and dtype must match the gather result");
    }
    if (invalid_id.dtype() != DType::Int32 || invalid_id.shape().rank() != 0) {
        throw std::invalid_argument("Embedding validation status must be an INT32 scalar");
    }

    detail::launch_embedding(weights.data(), tokens.data(), output.data(), static_cast<std::int32_t*>(invalid_id.data()),
                             weights.shape().extents()[0], weights.shape().extents()[1], tokens.shape().element_count(),
                             static_cast<int>(dtype_size(weights.dtype())), static_cast<int>(dtype_size(tokens.dtype())),
                             stream.device(), stream.native_handle());
}

}  // namespace nanoinfer
