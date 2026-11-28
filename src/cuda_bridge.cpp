#include "embedding_launcher.hpp"
#include "gemm_launcher.hpp"
#include "reduction_launcher.hpp"
#include "softmax_launcher.hpp"

#include <cstdio>
#include <exception>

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
        nanoinfer::detail::launch_softmax(input, output, rows, width, element_bytes,
                                          nanoinfer::Device::cuda(device_index), stream);
    }, error, error_size);
}
