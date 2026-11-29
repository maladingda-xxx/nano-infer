#include "attention_launcher.hpp"
#include "embedding_launcher.hpp"
#include "gemm_launcher.hpp"
#include "reduction_launcher.hpp"
#include "softmax_launcher.hpp"
#include "transformer_launcher.hpp"

#include <cstdio>
#include <exception>
#include <stdexcept>

namespace {

template <typename Launch>
int translate_errors(Launch launch, char* error, std::size_t error_size) noexcept {
    try {
        launch();
        return 0;
    } catch (const std::exception& exception) {
        std::snprintf(error, error_size, "%s", exception.what());
    } catch (...) {
        std::snprintf(error, error_size, "Unknown native CUDA error");
    }
    return 1;
}

nanoinfer::DType bridge_dtype(int element_bytes) {
    if (element_bytes == 4) {
        return nanoinfer::DType::Float32;
    }
    if (element_bytes == 2) {
        return nanoinfer::DType::Float16;
    }
    throw std::invalid_argument("Unsupported element size");
}

}  // namespace

// Private C ABI for the Python bridge. Exceptions never cross the boundary.
extern "C" int nanoinfer_embedding(
    const void* weights, const void* tokens, void* output, void* invalid_id,
    std::size_t vocab, std::size_t width, std::size_t count, int element_bytes,
    int token_bytes, int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_embedding(weights, tokens, output, static_cast<std::int32_t*>(invalid_id),
                                            vocab, width, count, element_bytes, token_bytes,
                                            nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_reduce_last(
    const void* input, void* output, std::size_t rows, std::size_t width, int element_bytes,
    int kind, int algorithm, int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_reduction(input, static_cast<float*>(output), rows, width, element_bytes,
                                            static_cast<nanoinfer::ReductionKind>(kind),
                                            static_cast<nanoinfer::ReductionAlgorithm>(algorithm),
                                            nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_gemm(
    const void* input, const void* weights, void* output, std::size_t rows, std::size_t columns, std::size_t inner,
    int element_bytes, int algorithm, int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_gemm(input, weights, output, {rows, columns, inner}, element_bytes,
                                       static_cast<nanoinfer::GemmAlgorithm>(algorithm),
                                       nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_softmax_last(
    const void* input, void* output, std::size_t rows, std::size_t width, int element_bytes,
    int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_softmax(input, output, rows, width, bridge_dtype(element_bytes),
                                          nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_rms_norm(
    const void* input, const void* weight, void* output, std::size_t rows, std::size_t width, float epsilon,
    int element_bytes, int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_rms_norm(input, weight, output, rows, width, epsilon, bridge_dtype(element_bytes),
                                           nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_rope(
    const void* input, const void* cosine, const void* sine, void* output, std::size_t count,
    std::size_t length, std::size_t width, int element_bytes, int device_index, cudaStream_t stream,
    char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_rope(input, cosine, sine, output, count, length, width, bridge_dtype(element_bytes),
                                       nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_activation(
    const void* input, const void* up, void* output, std::size_t count, int fused, int element_bytes,
    int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        if (fused != 0 && fused != 1) {
            throw std::invalid_argument("Unsupported activation operation");
        }
        nanoinfer::detail::launch_activation(input, up, output, count, fused == 1, bridge_dtype(element_bytes),
                                             nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_argmax(
    const void* input, void* output, std::size_t rows, std::size_t width, int element_bytes,
    int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_argmax(input, static_cast<std::int64_t*>(output), rows, width,
                                         bridge_dtype(element_bytes), nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}

extern "C" int nanoinfer_gqa_attention(
    const void* query, const void* key, const void* value, void* scores, void* probabilities, void* output,
    std::size_t batch, std::size_t query_heads, std::size_t kv_heads, std::size_t queries, std::size_t keys,
    std::size_t width, std::size_t query_start, int element_bytes, int device_index, cudaStream_t stream,
    char* error, std::size_t error_size) noexcept {
    return translate_errors([&] {
        nanoinfer::detail::launch_attention(query, key, value, scores, probabilities, output,
                                             {batch, query_heads, kv_heads, queries, keys, width, query_start},
                                             bridge_dtype(element_bytes), nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}
