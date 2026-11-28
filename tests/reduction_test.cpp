#include "nanoinfer/reduction.hpp"

#include "nanoinfer/cuda_check.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

using nanoinfer::DType;
using nanoinfer::Device;
using nanoinfer::ReductionAlgorithm;
using nanoinfer::ReductionKind;
using nanoinfer::Shape;
using nanoinfer::Stream;
using nanoinfer::Tensor;

constexpr std::array algorithms{ReductionAlgorithm::SharedMemory, ReductionAlgorithm::WarpShuffle};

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
    throw std::runtime_error("Expected reduction validation to fail");
}

void test_host() {
    using nanoinfer::reduction_output_shape;
    require(reduction_output_shape({2, 3, 257}) == Shape{2, 3}, "Wrong batched reduction shape");
    require(reduction_output_shape({0}) == Shape{}, "Rank one should reduce to a scalar");
    require(reduction_output_shape({0, 896}) == Shape{0}, "Wrong empty output shape");
    require_throws([] { (void)reduction_output_shape({}); });
    require_throws<std::overflow_error>([] {
        (void)reduction_output_shape({std::numeric_limits<std::size_t>::max(), 2, 0});
    });
}

template <typename Input>
void check_finite(const Stream& stream, DType dtype, std::size_t width) {
    constexpr std::size_t rows = 6;
    Tensor host_input(Device::cpu(), dtype, {2, 3, width});
    Tensor input(stream.device(), dtype, host_input.shape());
    Tensor output(stream.device(), DType::Float32, {2, 3});
    Tensor host_output(Device::cpu(), DType::Float32, output.shape());
    auto* data = static_cast<Input*>(host_input.data());
    const auto* results = static_cast<const float*>(host_output.data());
    std::array<float, rows> sums{};
    std::array<float, rows> maxima{};
    maxima.fill(-std::numeric_limits<float>::infinity());
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            const auto value = static_cast<float>(static_cast<int>((row * 7 + col * 3) % 19) - 23);
            data[row * width + col] = Input(value);
            sums[row] += value;
            maxima[row] = std::max(maxima[row], value);
        }
    }
    input.copy_from(host_input);

    for (const auto algorithm : algorithms) {
        nanoinfer::reduce_last(input, output, ReductionKind::Sum, stream, algorithm);
        stream.synchronize();
        host_output.copy_from(output);
        require(std::equal(sums.begin(), sums.end(), results), "Wrong reduction sum");
        nanoinfer::reduce_last(input, output, ReductionKind::Max, stream, algorithm);
        stream.synchronize();
        host_output.copy_from(output);
        require(std::equal(maxima.begin(), maxima.end(), results), "Wrong reduction maximum");
    }
}

void check_special_values(const Stream& stream) {
    const auto cpu = Device::cpu();
    const auto gpu = stream.device();
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array values{-inf, -inf, inf, -inf, nan, 42.0f, 13.0f, inf};
    Tensor host_input(cpu, DType::Float32, {4, 2});
    Tensor input(gpu, DType::Float32, host_input.shape());
    Tensor output(gpu, DType::Float32, {4});
    Tensor host_result(cpu, DType::Float32, {4});
    std::copy(values.begin(), values.end(), static_cast<float*>(host_input.data()));
    input.copy_from(host_input);
    const auto* results = static_cast<const float*>(host_result.data());

    for (const auto algorithm : algorithms) {
        nanoinfer::reduce_last(input, output, ReductionKind::Sum, stream, algorithm);
        stream.synchronize();
        host_result.copy_from(output);
        require(results[0] == -inf && std::isnan(results[1]) && std::isnan(results[2]) && results[3] == inf,
                "Wrong NaN or infinity handling in sum");
        nanoinfer::reduce_last(input, output, ReductionKind::Max, stream, algorithm);
        stream.synchronize();
        host_result.copy_from(output);
        require(results[0] == -inf && results[1] == inf && std::isnan(results[2]) && results[3] == inf,
                "Wrong NaN or infinity handling in max");
    }
}

void check_boundaries(const Stream& stream) {
    const auto gpu = stream.device();
    Tensor empty_row(gpu, DType::Float16, {0});
    Tensor scalar(gpu, DType::Float32, {});
    Tensor host_scalar(Device::cpu(), DType::Float32, {});
    const auto* result = static_cast<const float*>(host_scalar.data());
    NANOINFER_CUDA_CHECK(cudaMemsetAsync(scalar.data(), 0xff, scalar.size_bytes(), stream.native_handle()));
    nanoinfer::reduce_last(empty_row, scalar, ReductionKind::Sum, stream);
    stream.synchronize();
    host_scalar.copy_from(scalar);
    require(*result == 0.0f && !std::signbit(*result), "Empty sum should produce positive zero");

    Tensor empty_input(gpu, DType::Float32, {2, 0, 17});
    Tensor empty_output(gpu, DType::Float32, {2, 0});
    nanoinfer::reduce_last(empty_input, empty_output, ReductionKind::Max, stream);
    stream.synchronize();
    require(empty_output.size_bytes() == 0, "Wrong empty result size");

    Tensor cpu_input(Device::cpu(), DType::Float32, {1});
    Tensor bad_type(gpu, DType::Int32, {0});
    require_throws([&] { nanoinfer::reduce_last(empty_row, scalar, ReductionKind::Max, stream); });
    require_throws([&] { nanoinfer::reduce_last(cpu_input, scalar, ReductionKind::Sum, stream); });
    require_throws([&] { nanoinfer::reduce_last(empty_input, scalar, ReductionKind::Sum, stream); });
    require_throws([&] { nanoinfer::reduce_last(bad_type, scalar, ReductionKind::Sum, stream); });
}

void test_cuda() {
    const auto device = Device::cuda();
    NANOINFER_CUDA_CHECK(cudaSetDevice(device.index()));
    const Stream stream(device);
    for (const unsigned width : {1u, 31u, 32u, 33u, 255u, 256u, 257u, 896u, 4864u, 151936u}) {
        check_finite<float>(stream, DType::Float32, width);
        check_finite<__half>(stream, DType::Float16, width);
    }
    check_special_values(stream);
    check_boundaries(stream);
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
            throw std::invalid_argument("Usage: reduction_test host|cuda");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
