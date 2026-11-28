#include "nanoinfer/softmax.hpp"
#include "nanoinfer/cuda_check.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {

using nanoinfer::DType;
using nanoinfer::Device;
using nanoinfer::Shape;
using nanoinfer::Stream;
using nanoinfer::Tensor;
using nanoinfer::softmax_last;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Operation>
void require_invalid_argument(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected Softmax validation to fail");
}

template <typename Value>
void check_rows(const Stream& stream, DType dtype, const Tensor& host_input) {
    const auto& shape = host_input.shape();
    Tensor input(stream.device(), dtype, shape);
    Tensor output(stream.device(), dtype, shape);
    Tensor host_output(Device::cpu(), dtype, shape);
    input.copy_from(host_input);
    NANOINFER_CUDA_CHECK(cudaMemsetAsync(output.data(), 0x3f, output.size_bytes(), stream.native_handle()));
    softmax_last(input, output, stream);
    stream.synchronize();
    host_output.copy_from(output);

    const auto width = shape.extents().back();
    const auto rows = shape.element_count() / width;
    const auto* values = static_cast<const Value*>(host_input.data());
    const auto* probabilities = static_cast<const Value*>(host_output.data());
    constexpr bool fp16 = std::is_same_v<Value, __half>;
    constexpr double rtol = fp16 ? 1e-3 : 2e-5;
    constexpr double atol = fp16 ? 5e-7 : 1e-7;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto* row_input = values + row * width;
        const auto* row_output = probabilities + row * width;
        double maximum = -std::numeric_limits<double>::infinity();
        bool has_nan = false;
        for (std::size_t col = 0; col < width; ++col) {
            const double value = static_cast<float>(row_input[col]);
            maximum = std::max(maximum, value);
            has_nan = has_nan || std::isnan(value);
        }
        if (has_nan || !std::isfinite(maximum)) {
            for (std::size_t col = 0; col < width; ++col) {
                require(std::isnan(static_cast<float>(row_output[col])), "Expected a row of NaN probabilities");
            }
            continue;
        }

        double sum = 0.0;
        for (std::size_t col = 0; col < width; ++col) {
            sum += std::exp(static_cast<float>(row_input[col]) - maximum);
        }
        double probability_sum = 0.0;
        for (std::size_t col = 0; col < width; ++col) {
            const double value = static_cast<float>(row_input[col]);
            const double expected = std::exp(value - maximum) / sum;
            const double actual = static_cast<float>(row_output[col]);
            if (std::isinf(value)) {
                require(actual == 0.0, "Masked probability must be exactly zero");
            }
            require(std::abs(actual - expected) <= atol + rtol * expected, "Softmax differs from the CPU oracle");
            probability_sum += actual;
        }
        require(std::abs(probability_sum - 1.0) <= rtol, "Softmax row does not sum to one");
    }
}

template <typename Value>
void check_finite(const Stream& stream, DType dtype, const Shape& shape) {
    const auto width = shape.extents().back();
    Tensor input(Device::cpu(), dtype, shape);
    auto* values = static_cast<Value*>(input.data());
    const auto count = shape.element_count();
    for (std::size_t index = 0; index < count; ++index) {
        const auto row = index / width;
        const auto col = index % width;
        const float value = col % 5 == 4 ? -std::numeric_limits<float>::infinity()
                                         : 1000.0f + static_cast<float>((row * 7 + col * 3) % 19);
        values[index] = static_cast<Value>(value);
    }
    check_rows<Value>(stream, dtype, input);
}

template <typename Value>
void check_nonfinite(const Stream& stream, DType dtype) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array values{-inf, -inf, -inf, inf, 0.0f, -inf, 0.0f, nan, -inf, 1000.0f, 1000.0f, -inf};
    Tensor input(Device::cpu(), dtype, {4, 3});
    std::transform(values.begin(), values.end(), static_cast<Value*>(input.data()),
                   [](float value) { return static_cast<Value>(value); });
    check_rows<Value>(stream, dtype, input);
}

void check_metadata(const Stream& stream) {
    const auto gpu = stream.device();
    for (const auto& shape : {Shape{2, 0}, Shape{0, 257}}) {
        Tensor empty(gpu, DType::Float32, shape);
        Tensor output(gpu, DType::Float32, shape);
        softmax_last(empty, output, stream);
        require(output.size_bytes() == 0, "Wrong empty result size");
    }

    Tensor scalar(gpu, DType::Float32, {});
    Tensor values(gpu, DType::Float32, {1, 2});
    Tensor wrong_shape(gpu, DType::Float32, {2});
    Tensor wrong_dtype(gpu, DType::Float16, values.shape());
    Tensor int_values(gpu, DType::Int32, values.shape());
    Tensor host(Device::cpu(), DType::Float32, values.shape());
    require_invalid_argument([&] { softmax_last(scalar, scalar, stream); });
    require_invalid_argument([&] { softmax_last(values, values, stream); });
    require_invalid_argument([&] { softmax_last(values, wrong_shape, stream); });
    require_invalid_argument([&] { softmax_last(values, wrong_dtype, stream); });
    require_invalid_argument([&] { softmax_last(int_values, int_values, stream); });
    require_invalid_argument([&] { softmax_last(host, values, stream); });
    stream.synchronize();
}

}  // namespace

int main() {
    try {
        const Stream stream(Device::cuda());
        check_metadata(stream);
        check_finite<float>(stream, DType::Float32, {1});
        for (const auto width : {31u, 32u, 33u, 255u, 256u, 257u, 4097u}) {
            check_finite<float>(stream, DType::Float32, {2, 3, width});
            check_finite<__half>(stream, DType::Float16, {2, 3, width});
        }
        check_finite<float>(stream, DType::Float32, {65537, 3});
        check_nonfinite<float>(stream, DType::Float32);
        check_nonfinite<__half>(stream, DType::Float16);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
