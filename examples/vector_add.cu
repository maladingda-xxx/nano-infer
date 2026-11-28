#include "device_buffer.hpp"

#include <iostream>
#include <string_view>
#include <vector>

namespace {

constexpr int threads_per_block = 256;

__global__ void vector_add(const float* lhs, const float* rhs, float* output, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = lhs[index] + rhs[index];
    }
}

void launch_vector_add(const float* lhs, const float* rhs, float* output, std::size_t count) {
    if (count == 0) {
        return;
    }
    const auto blocks = static_cast<unsigned int>(1 + (count - 1) / threads_per_block);
    vector_add<<<blocks, threads_per_block>>>(lhs, rhs, output, count);
    CUDA_CHECK(cudaGetLastError());
}

void verify_vector_add(std::size_t count) {
    if (count == 0) {
        launch_vector_add(nullptr, nullptr, nullptr, count);
        return;
    }

    std::vector<float> lhs(count);
    std::vector<float> rhs(count);
    std::vector<float> output(count);
    for (std::size_t i = 0; i < count; ++i) {
        lhs[i] = (static_cast<int>(i % 97) - 48) * 0.25F;
        rhs[i] = (static_cast<int>((i * 7) % 89) - 44) * 0.125F;
    }

    auto device_lhs = nanoinfer::example::allocate_device<float>(count);
    auto device_rhs = nanoinfer::example::allocate_device<float>(count);
    auto device_output = nanoinfer::example::allocate_device<float>(count);
    const auto bytes = count * sizeof(float);
    CUDA_CHECK(cudaMemcpy(device_lhs.get(), lhs.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_rhs.get(), rhs.data(), bytes, cudaMemcpyHostToDevice));
    // All-ones float bits encode NaN and make missing kernel writes fail comparison.
    CUDA_CHECK(cudaMemset(device_output.get(), 0xff, bytes));

    launch_vector_add(device_lhs.get(), device_rhs.get(), device_output.get(), count);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), device_output.get(), bytes, cudaMemcpyDeviceToHost));

    for (std::size_t i = 0; i < count; ++i) {
        const float expected = lhs[i] + rhs[i];
        if (output[i] != expected) {
            throw std::runtime_error("count=" + std::to_string(count) + ", index=" +
                                     std::to_string(i) + ", expected=" + std::to_string(expected) +
                                     ", got=" + std::to_string(output[i]));
        }
    }
}

class Event {
public:
    Event() { CUDA_CHECK(cudaEventCreate(&handle)); }
    ~Event() { (void)cudaEventDestroy(handle); }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t handle{};
};

void benchmark_vector_add(const cudaDeviceProp& device) {
    constexpr std::size_t count = 1 << 22;
    constexpr int warmup_iterations = 10;
    constexpr int measured_iterations = 100;
    constexpr auto bytes = count * sizeof(float);

    auto lhs = nanoinfer::example::allocate_device<float>(count);
    auto rhs = nanoinfer::example::allocate_device<float>(count);
    auto output = nanoinfer::example::allocate_device<float>(count);
    CUDA_CHECK(cudaMemset(lhs.get(), 0, bytes));
    CUDA_CHECK(cudaMemset(rhs.get(), 0, bytes));

    for (int i = 0; i < warmup_iterations; ++i) {
        launch_vector_add(lhs.get(), rhs.get(), output.get(), count);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    Event start;
    Event stop;
    CUDA_CHECK(cudaEventRecord(start.handle));
    for (int i = 0; i < measured_iterations; ++i) {
        launch_vector_add(lhs.get(), rhs.get(), output.get(), count);
    }
    CUDA_CHECK(cudaEventRecord(stop.handle));
    CUDA_CHECK(cudaEventSynchronize(stop.handle));

    float elapsed_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start.handle, stop.handle));
    if (elapsed_ms <= 0) {
        throw std::runtime_error("CUDA event interval must be positive");
    }
    const double average_ms = static_cast<double>(elapsed_ms) / measured_iterations;
    const double effective_gb_per_second = 3.0 * bytes / (average_ms * 1e6);
    std::cout << "device=" << device.name << ", SM=" << device.major << '.' << device.minor
              << ", elements=" << count << ", dtype=FP32, threads_per_block=" << threads_per_block
              << ", warmup=" << warmup_iterations << ", iterations=" << measured_iterations
              << ", total_ms=" << elapsed_ms << ", mean_ms=" << average_ms
              << ", effective_GB_per_s=" << effective_gb_per_second << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::string_view(argv[1]) == "--benchmark";
    if (argc != 1 && !benchmark) {
        std::cerr << "Usage: vector_add [--benchmark]\n";
        return 2;
    }

    try {
        cudaDeviceProp device{};
        CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
        for (const std::size_t count : {0, 1, 255, 256, 257, 65537}) {
            verify_vector_add(count);
        }
        std::cout << "Vector Add matches CPU for sizes 0, 1, 255, 256, 257, 65537\n";
        if (benchmark) {
            benchmark_vector_add(device);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vector_add: " << error.what() << '\n';
        return 1;
    }
}
