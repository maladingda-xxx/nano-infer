#include "embedding_launcher.hpp"

#include <cstdio>
#include <exception>

// Private C ABI for the Python bridge. Exceptions never cross the boundary.
extern "C" int nanoinfer_embedding(
    const void* weights, const void* tokens, void* output, void* invalid_id,
    std::size_t vocab, std::size_t width, std::size_t count, int element_bytes,
    int token_bytes, int device_index, cudaStream_t stream, char* error, std::size_t error_size) noexcept {
    try {
        nanoinfer::detail::launch_embedding(weights, tokens, output, static_cast<std::int32_t*>(invalid_id),
                                            vocab, width, count, element_bytes, token_bytes,
                                            nanoinfer::Device::cuda(device_index), stream);
        return 0;
    } catch (const std::exception& exception) {
        std::snprintf(error, error_size, "%s", exception.what());
    } catch (...) {
        std::snprintf(error, error_size, "Unknown native embedding error");
    }
    return 1;
}
