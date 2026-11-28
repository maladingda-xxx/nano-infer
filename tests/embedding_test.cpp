#include "nanoinfer/embedding.hpp"

#include "nanoinfer/cuda_check.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

using nanoinfer::DType;
using nanoinfer::Device;
using nanoinfer::Shape;
using nanoinfer::Stream;
using nanoinfer::Tensor;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error = std::invalid_argument, typename Operation>
void require_throws(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected embedding validation to fail");
}

void test_host() {
    using nanoinfer::embedding_output_shape;
    require(embedding_output_shape({9, 257}, {2, 3}) == Shape{2, 3, 257}, "Wrong batched shape");
    require(embedding_output_shape({9, 1}, {}) == Shape{1}, "Wrong scalar gather shape");
    require(embedding_output_shape({9, 896}, {2, 0}) == Shape{2, 0, 896}, "Wrong empty gather shape");
    require_throws([] { (void)embedding_output_shape({9}, {1}); });
    require_throws([] { (void)embedding_output_shape({9, 0}, {1}); });
    require_throws([] { (void)embedding_output_shape({0, 9}, {1}); });
    require_throws<std::overflow_error>([] {
        (void)embedding_output_shape({1, 2}, {std::numeric_limits<std::size_t>::max()});
    });
}

template <typename Token>
void check_gather(const Stream& stream, DType dtype, DType token_dtype, std::size_t width) {
    constexpr std::array<Token, 6> ids{3, 0, 2, 3, -1, 4};
    const auto cpu = Device::cpu();
    const auto gpu = stream.device();
    const auto row_bytes = width * nanoinfer::dtype_size(dtype);
    Tensor host_weights(cpu, dtype, {4, width});
    Tensor host_tokens(cpu, token_dtype, {2, 3});
    Tensor host_output(cpu, dtype, {2, 3, width});
    Tensor host_status(cpu, DType::Int32, {});
    Tensor weights(gpu, dtype, host_weights.shape());
    Tensor tokens(gpu, token_dtype, host_tokens.shape());
    Tensor output(gpu, dtype, host_output.shape());
    Tensor status(gpu, DType::Int32, {});

    auto* table = static_cast<std::uint8_t*>(host_weights.data());
    for (std::size_t index = 0; index < host_weights.size_bytes(); ++index) {
        table[index] = static_cast<std::uint8_t>(index * 17 + index / row_bytes);
    }
    std::memcpy(host_tokens.data(), ids.data(), host_tokens.size_bytes());
    weights.copy_from(host_weights);
    tokens.copy_from(host_tokens);

    const auto run = [&] {
        nanoinfer::embedding(weights, tokens, output, status, stream);
        stream.synchronize();
        host_output.copy_from(output);
        host_status.copy_from(status);
    };
    run();
    const auto* result = static_cast<const std::uint8_t*>(host_output.data());
    const auto* invalid = static_cast<const std::int32_t*>(host_status.data());
    require(*invalid == 1, "Invalid IDs were not reported");
    for (std::size_t row = 0; row < 4; ++row) {
        require(std::memcmp(result + row * row_bytes, table + ids[row] * row_bytes, row_bytes) == 0,
                "Embedding did not preserve a weight row bit for bit");
    }
    for (std::size_t index = 4 * row_bytes; index < 6 * row_bytes; ++index) {
        require(result[index] == 0, "Invalid row was not zero-filled");
    }

    auto* token_data = static_cast<Token*>(host_tokens.data());
    token_data[4] = 1;
    token_data[5] = 0;
    tokens.copy_from(host_tokens);
    run();
    require(*invalid == 0, "Reusable status was not reset");
    for (std::size_t row = 0; row < ids.size(); ++row) {
        require(std::memcmp(result + row * row_bytes, table + token_data[row] * row_bytes, row_bytes) == 0,
                "Embedding returned a wrong row after status reuse");
    }

    Tensor empty_tokens(gpu, token_dtype, {2, 0});
    Tensor empty_output(gpu, dtype, {2, 0, width});
    NANOINFER_CUDA_CHECK(cudaMemsetAsync(status.data(), 0xff, status.size_bytes(), stream.native_handle()));
    nanoinfer::embedding(weights, empty_tokens, empty_output, status, stream);
    stream.synchronize();
    host_status.copy_from(status);
    require(*invalid == 0, "Empty input did not clear status on the stream");

    require_throws([&] { nanoinfer::embedding(weights, host_tokens, output, status, stream); });
    require_throws([&] { nanoinfer::embedding(weights, tokens, empty_output, status, stream); });
    require_throws([&] { nanoinfer::embedding(weights, tokens, output, tokens, stream); });
    require_throws([&] { nanoinfer::embedding(weights, weights, output, status, stream); });
}

void test_cuda() {
    const auto device = Device::cuda();
    NANOINFER_CUDA_CHECK(cudaSetDevice(device.index()));
    const Stream stream(device);
    check_gather<std::int64_t>(stream, DType::Float32, DType::Int64, 257);
    check_gather<std::int32_t>(stream, DType::Float16, DType::Int32, 896);
    check_gather<std::int64_t>(stream, DType::BFloat16, DType::Int64, 1);

    Tensor weights(device, DType::Float32, {2, 1});
    Tensor tokens(device, DType::Int32, {2});
    Tensor status(device, DType::Int32, {});
    require_throws([&] { nanoinfer::embedding(weights, tokens, weights, status, stream); });
    Tensor scalar_token(device, DType::Int32, {});
    Tensor scalar_output(device, DType::Float32, {1});
    require_throws([&] { nanoinfer::embedding(weights, scalar_token, scalar_output, scalar_token, stream); });
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc == 2 ? argv[1] : "";
        if (mode == "host") {
            test_host();
        } else if (mode == "cuda") {
            test_cuda();
        } else {
            throw std::invalid_argument("Usage: embedding_test host|cuda");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
