#include "nanoinfer/cublas_gemm.hpp"
#include "nanoinfer/cuda_check.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {

using nanoinfer::CublasGemm;
using nanoinfer::DType;
using nanoinfer::Device;
using nanoinfer::EventTimer;
using nanoinfer::GemmAlgorithm;
using nanoinfer::Shape;
using nanoinfer::Stream;
using nanoinfer::Tensor;

struct Dimensions {
    std::size_t m;
    std::size_t n;
    std::size_t k;
};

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
    throw std::runtime_error("Expected GEMM validation to fail");
}

void test_host() {
    using nanoinfer::gemm_output_shape;
    require(gemm_output_shape({17, 7}, {33, 7}) == Shape{17, 33}, "Wrong rectangular GEMM shape");
    require(gemm_output_shape({3, 0}, {5, 0}) == Shape{3, 5}, "Wrong empty product shape");
    require(gemm_output_shape({0, 5}, {3, 5}) == Shape{0, 3}, "Wrong empty output shape");
    require_invalid_argument([] { (void)gemm_output_shape({7}, {8, 7}); });
    require_invalid_argument([] { (void)gemm_output_shape({2, 7}, {8, 9}); });
    require_invalid_argument([] {
        (void)gemm_output_shape({static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1, 0}, {1, 0});
    });
}

template <typename T>
void fill(Tensor& tensor, unsigned seed, float scale) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> sample(-7, 7);
    auto* values = static_cast<T*>(tensor.data());
    for (std::size_t index = 0; index < tensor.size_bytes() / sizeof(T); ++index) {
        values[index] = T(static_cast<float>(sample(generator)) * scale);
    }
}

template <typename Benchmark>
void for_each_backend(const Tensor& input, const Tensor& weights, Tensor& output,
                      const Stream& stream, const CublasGemm& cublas, Benchmark run) {
    run("naive", [&] { nanoinfer::gemm(input, weights, output, stream, GemmAlgorithm::Naive); });
    run("tiled", [&] { nanoinfer::gemm(input, weights, output, stream, GemmAlgorithm::Tiled); });
    run("cublas", [&] { cublas.run(input, weights, output); });
}

template <typename T>
void check_product(const Stream& stream, const CublasGemm& cublas, DType dtype, Dimensions dims) {
    const auto [m, n, k] = dims;
    const auto cpu = Device::cpu();
    const auto gpu = stream.device();
    Tensor host_input(cpu, dtype, {m, k});
    Tensor host_weights(cpu, dtype, {n, k});
    Tensor host_output(cpu, dtype, {m, n});
    Tensor input(gpu, dtype, host_input.shape());
    Tensor weights(gpu, dtype, host_weights.shape());
    Tensor output(gpu, dtype, host_output.shape());
    fill<T>(host_input, 13, 1.0f);
    fill<T>(host_weights, 17, 1.0f);
    input.copy_from(host_input);
    weights.copy_from(host_weights);
    const auto* x = static_cast<const T*>(host_input.data());
    const auto* w = static_cast<const T*>(host_weights.data());

    for_each_backend(input, weights, output, stream, cublas, [&](const char* backend, auto run) {
        if (output.size_bytes()) {
            NANOINFER_CUDA_CHECK(cudaMemsetAsync(output.data(), 0xff, output.size_bytes(), stream.native_handle()));
        }
        run();
        stream.synchronize();
        host_output.copy_from(output);
        const auto* y = static_cast<const T*>(host_output.data());
        for (std::size_t row = 0; row < m; ++row) {
            for (std::size_t col = 0; col < n; ++col) {
                float dot = 0.0f;
                for (std::size_t p = 0; p < k; ++p) {
                    dot += static_cast<float>(x[row * k + p]) * static_cast<float>(w[col * k + p]);
                }
                if (static_cast<float>(y[row * n + col]) != static_cast<float>(T(dot))) {
                    std::cerr << "backend=" << backend << " M=" << m << " N=" << n << " K=" << k
                              << " row=" << row << " col=" << col << '\n';
                    throw std::runtime_error("GEMM disagrees with the CPU oracle");
                }
            }
        }
    });
}

void test_cuda() {
    const auto device = Device::cuda();
    NANOINFER_CUDA_CHECK(cudaSetDevice(device.index()));
    const Stream stream(device);
    const CublasGemm cublas(stream);
    for (const auto dims : {Dimensions{0, 5, 7}, {3, 0, 7}, {3, 5, 0}, {1, 1, 1}, {3, 7, 5},
                           {15, 16, 17}, {17, 33, 19}, {1, 128, 896}, {2, 896, 4864}}) {
        check_product<float>(stream, cublas, DType::Float32, dims);
        check_product<__half>(stream, cublas, DType::Float16, dims);
    }

    Tensor input(device, DType::Float32, {2, 2});
    Tensor weights(device, DType::Float32, {2, 2});
    Tensor bad_type(device, DType::Float16, {2, 2});
    Tensor bad_shape(device, DType::Float32, {4});
    Tensor host_output(Device::cpu(), DType::Float32, {2, 2});
    require_invalid_argument([&] { nanoinfer::gemm(input, weights, input, stream); });
    require_invalid_argument([&] { nanoinfer::gemm(input, weights, bad_type, stream); });
    require_invalid_argument([&] { cublas.run(input, weights, bad_shape); });
    require_invalid_argument([&] { cublas.run(input, weights, host_output); });
    require_invalid_argument([&] { cublas.run(input, weights, weights); });
}

template <typename T>
void benchmark(Dimensions dims, DType dtype, std::string_view precision) {
    constexpr int warmup = 3;
    constexpr int trials = 3;
    constexpr int iterations = 10;
    const auto [m, n, k] = dims;
    const auto cpu = Device::cpu();
    const auto gpu = Device::cuda();
    NANOINFER_CUDA_CHECK(cudaSetDevice(gpu.index()));
    cudaDeviceProp info{};
    NANOINFER_CUDA_CHECK(cudaGetDeviceProperties(&info, gpu.index()));
    int cublas_version = 0;
    require(cublasGetVersion(nullptr, &cublas_version) == CUBLAS_STATUS_SUCCESS, "Cannot query cuBLAS version");
    std::cout << "device=" << info.name << " SM=" << info.major << '.' << info.minor
              << " cuBLAS=" << cublas_version << " dtype=" << precision << " M=" << m << " N=" << n << " K=" << k
              << " warmup=" << warmup << " trials=" << trials << " iterations=" << iterations << '\n';

    const Stream stream(gpu);
    const CublasGemm cublas(stream);
    EventTimer timer(gpu);
    Tensor input(gpu, dtype, {m, k});
    Tensor weights(gpu, dtype, {n, k});
    Tensor output(gpu, dtype, {m, n});
    {
        Tensor host_input(cpu, dtype, input.shape());
        Tensor host_weights(cpu, dtype, weights.shape());
        fill<T>(host_input, 13, 0.0625f);
        fill<T>(host_weights, 17, 0.0625f);
        input.copy_from(host_input);
        weights.copy_from(host_weights);
    }

    for_each_backend(input, weights, output, stream, cublas, [&](const char* backend, auto run) {
        for (int sample = 0; sample < warmup; ++sample) {
            run();
        }
        stream.synchronize();
        std::array<double, trials> samples{};
        for (auto& milliseconds : samples) {
            timer.start(stream);
            for (int iteration = 0; iteration < iterations; ++iteration) {
                run();
            }
            milliseconds = static_cast<double>(timer.stop(stream)) / iterations;
            require(std::isfinite(milliseconds) && milliseconds > 0.0, "Invalid GEMM event time");
        }
        auto sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        const double median = sorted[trials / 2];
        const double flops = 2.0 * static_cast<double>(m) * n * k;
        std::cout << std::setprecision(8) << "backend=" << backend << " trial_ms_per_launch=";
        for (const auto time : samples) {
            std::cout << ' ' << time;
        }
        std::cout << " median_ms_per_launch=" << median << " GFLOPS=" << flops / (median * 1e6) << '\n';
    });
}

std::size_t parse_dimension(std::string_view value) {
    int dimension = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, dimension);
    if (parsed.ec != std::errc{} || parsed.ptr != end || dimension <= 0) {
        throw std::invalid_argument("Benchmark dimensions must be positive signed 32-bit integers");
    }
    return static_cast<std::size_t>(dimension);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc >= 2 ? argv[1] : "";
        if (argc == 2 && mode == "host") {
            test_host();
        } else if (argc == 2 && mode == "cuda") {
            test_cuda();
        } else if (argc == 6 && mode == "benchmark") {
            const std::string_view precision = argv[2];
            const Dimensions dims{parse_dimension(argv[3]), parse_dimension(argv[4]), parse_dimension(argv[5])};
            if (precision == "fp32") {
                benchmark<float>(dims, DType::Float32, precision);
            } else if (precision == "fp16") {
                benchmark<__half>(dims, DType::Float16, precision);
            } else {
                throw std::invalid_argument("Benchmark dtype must be fp32 or fp16");
            }
        } else {
            throw std::invalid_argument("Usage: gemm_test host|cuda|benchmark <fp32|fp16> <M> <N> <K>");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
