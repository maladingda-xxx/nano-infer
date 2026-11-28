#include "nanoinfer/cuda_check.hpp"
#include "nanoinfer/cuda_execution.hpp"
#include "nanoinfer/tensor.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

using nanoinfer::DType;
using nanoinfer::Device;
using nanoinfer::EventTimer;
using nanoinfer::Shape;
using nanoinfer::Stream;
using nanoinfer::Tensor;

constexpr std::array dtype_sizes{
    std::pair{DType::Float32, 4u},
    std::pair{DType::Float16, 2u},
    std::pair{DType::BFloat16, 2u},
    std::pair{DType::Int32, 4u},
    std::pair{DType::Int64, 8u},
};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Operation>
void require_throws(Operation operation, const char* message) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void fill_bytes(Tensor& tensor) {
    auto* bytes = static_cast<std::uint8_t*>(tensor.data());
    for (std::size_t index = 0; index < tensor.size_bytes(); ++index) {
        bytes[index] = static_cast<std::uint8_t>(index * 17u + 3u);
    }
}

void require_equal_bytes(const Tensor& actual, const Tensor& expected) {
    require(actual.size_bytes() == expected.size_bytes(), "Tensor byte counts differ");
    require(std::memcmp(actual.data(), expected.data(), actual.size_bytes()) == 0, "Tensor contents differ");
}

void test_host() {
    static_assert(!std::is_copy_constructible_v<Tensor>);
    static_assert(std::is_nothrow_move_assignable_v<Tensor>);
    static_assert(!std::is_copy_constructible_v<nanoinfer::Buffer>);

    const auto host = Device::cpu();
    require(!host.is_cuda() && Device::cuda().is_cuda() && Device::cuda(1).index() == 1, "Device metadata mismatch");
    require(Device::cuda() != Device::cuda(1) && host != Device::cuda(), "Device equality mismatch");
    require_throws<std::invalid_argument>([] { (void)Device::cuda(-1); }, "Negative CUDA ordinal accepted");
    require_throws<std::invalid_argument>([&] { (void)Stream(host); }, "CPU stream accepted");
    require_throws<std::invalid_argument>([&] { (void)EventTimer(host); }, "CPU timer accepted");

    const Shape shape{2, 3, 5};
    require(shape.rank() == 3 && shape.extents()[2] == 5 && shape.element_count() == 30, "Shape metadata mismatch");
    require(Shape{}.rank() == 0 && Shape{}.element_count() == 1, "Scalar shape mismatch");
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(Shape{maximum, 2, 0}.element_count() == 0, "Empty shape should have zero elements");
    require_throws<std::overflow_error>([&] { (void)Shape{maximum, 2}; }, "Shape overflow accepted");
    require_throws<std::overflow_error>(
        [&] { (void)Tensor(host, DType::Int64, {maximum}); }, "Tensor byte size overflow accepted");
    require_throws<std::invalid_argument>(
        [&] { (void)Tensor(host, static_cast<DType>(99), {0}); }, "Invalid dtype accepted");

    Tensor scalar(host, DType::Float32, {});
    require(scalar.size_bytes() == 4 && scalar.data() != nullptr, "Scalar allocation mismatch");
    Tensor empty_host(host, DType::Float16, {2, 0});
    Tensor empty_cuda(Device::cuda(), DType::Float16, {2, 0});
    require(empty_host.data() == nullptr && empty_cuda.data() == nullptr, "Empty tensor allocated storage");
    empty_cuda.copy_from(empty_host);
    empty_host.copy_from(empty_cuda);
    const Tensor another_gpu(Device::cuda(1), DType::Float16, {2, 0});
    require_throws<std::invalid_argument>(
        [&] { empty_cuda.copy_from(another_gpu); }, "Cross-device CUDA copy accepted");

    for (const auto& [dtype, width] : dtype_sizes) {
        Tensor source(host, dtype, shape);
        Tensor destination(host, dtype, shape);
        require(nanoinfer::dtype_size(dtype) == width && source.size_bytes() == 30 * width, "Dtype width mismatch");
        fill_bytes(source);
        destination.copy_from(source);
        require_equal_bytes(destination, source);
        destination.copy_from(destination);
        require_equal_bytes(destination, source);
    }

    Tensor source(host, DType::Float32, shape);
    Tensor wrong_shape(host, DType::Float32, {30});
    Tensor wrong_dtype(host, DType::Int32, shape);
    require_throws<std::invalid_argument>([&] { wrong_shape.copy_from(source); }, "Copy accepted wrong shape");
    require_throws<std::invalid_argument>([&] { wrong_dtype.copy_from(source); }, "Copy accepted wrong dtype");

    fill_bytes(source);
    const auto* pointer = source.data();
    Tensor moved(std::move(source));
    require(moved.data() == pointer && source.data() == nullptr, "Move constructor did not transfer ownership");
    scalar = std::move(moved);
    require(scalar.data() == pointer && moved.data() == nullptr, "Move assignment did not transfer ownership");
    require(scalar.device() == host && scalar.shape() == shape && scalar.size_bytes() == 120, "Moved tensor metadata mismatch");

    NANOINFER_CUDA_CHECK(cudaSuccess);
    try {
        NANOINFER_CUDA_CHECK(cudaErrorInvalidValue);
    } catch (const nanoinfer::CudaError& error) {
        require(error.status() == cudaErrorInvalidValue, "CUDA error lost status");
        require(std::string_view(error.what()).find("cudaErrorInvalidValue") != std::string_view::npos,
                "CUDA error lost operation context");
        return;
    }
    throw std::runtime_error("CUDA error status was accepted");
}

void test_cuda_transfers(Device device) {
    const Shape shape{3, 257};
    for (const auto& [dtype, width] : dtype_sizes) {
        Tensor source(Device::cpu(), dtype, shape);
        Tensor uploaded(device, dtype, shape);
        Tensor copied(device, dtype, shape);
        Tensor downloaded(Device::cpu(), dtype, shape);
        require(uploaded.size_bytes() == 3 * 257 * width, "CUDA tensor size mismatch");
        cudaPointerAttributes attributes{};
        NANOINFER_CUDA_CHECK(cudaPointerGetAttributes(&attributes, uploaded.data()));
        require(attributes.type == cudaMemoryTypeDevice && attributes.device == device.index(), "CUDA allocation ownership mismatch");

        fill_bytes(source);
        uploaded.copy_from(source);
        downloaded.copy_from(uploaded);
        require_equal_bytes(downloaded, source);

        copied.copy_from(uploaded);
        uploaded = std::move(copied);
        require(copied.data() == nullptr, "CUDA move left a second owner");
        std::memset(downloaded.data(), 0, downloaded.size_bytes());
        downloaded.copy_from(uploaded);
        require_equal_bytes(downloaded, source);
    }
}

void test_cuda_stream_and_timer(Device device) {
    constexpr std::size_t elements = 256 * 1024;
    constexpr int warmup = 3;
    constexpr int iterations = 10;
    Tensor source(Device::cpu(), DType::Int32, {elements});
    Tensor uploaded(device, DType::Int32, {elements});
    Tensor copied(device, DType::Int32, {elements});
    fill_bytes(source);
    uploaded.copy_from(source);

    const Stream stream(device);
    const Stream other(device);
    EventTimer timer(device);
    require_throws<std::logic_error>([&] { (void)timer.stop(stream); }, "Timer stopped before start");
    timer.start(stream);
    require_throws<std::logic_error>([&] { timer.start(stream); }, "Timer accepted a second start");
    require_throws<std::invalid_argument>([&] { (void)timer.stop(other); }, "Timer accepted a different stop stream");
    (void)timer.stop(stream);

    const auto submit_copy = [&] {
        NANOINFER_CUDA_CHECK(cudaMemcpyAsync(copied.data(), uploaded.data(), copied.size_bytes(),
                                            cudaMemcpyDeviceToDevice, stream.native_handle()));
    };
    for (int index = 0; index < warmup; ++index) {
        submit_copy();
    }
    // Clear the warm-up result so the later comparison checks a timed copy.
    NANOINFER_CUDA_CHECK(cudaMemsetAsync(copied.data(), 0, copied.size_bytes(), stream.native_handle()));
    stream.synchronize();

    timer.start(stream);
    for (int index = 0; index < iterations; ++index) {
        submit_copy();
    }
    const float elapsed = timer.stop(stream);
    require(std::isfinite(elapsed) && elapsed >= 0.0f, "CUDA event returned an invalid duration");
    Tensor downloaded(Device::cpu(), DType::Int32, {elements});
    downloaded.copy_from(copied);
    require_equal_bytes(downloaded, source);

    std::cout << "timer: copy_bytes=" << copied.size_bytes() << " warmup=" << warmup
              << " iterations=" << iterations << " elapsed_ms=" << elapsed << '\n';
}

void test_cuda() {
    int count = 0;
    NANOINFER_CUDA_CHECK(cudaGetDeviceCount(&count));
    require(count > 0, "No visible CUDA devices");
    const auto device = Device::cuda();
    NANOINFER_CUDA_CHECK(cudaSetDevice(device.index()));
    cudaDeviceProp properties{};
    NANOINFER_CUDA_CHECK(cudaGetDeviceProperties(&properties, device.index()));
    std::cout << "device=" << properties.name << " SM=" << properties.major << '.' << properties.minor << '\n';

    test_cuda_transfers(device);
    test_cuda_stream_and_timer(device);

    std::size_t before = 0;
    std::size_t total = 0;
    NANOINFER_CUDA_CHECK(cudaMemGetInfo(&before, &total));
    constexpr std::size_t allocation_bytes = 4 * 1024 * 1024;
    constexpr int repetitions = 32;
    for (int index = 0; index < repetitions; ++index) {
        const nanoinfer::Buffer buffer(device, allocation_bytes);
        require(buffer.data() != nullptr && buffer.size_bytes() == allocation_bytes, "Repeated allocation failed");
    }
    std::size_t after = 0;
    NANOINFER_CUDA_CHECK(cudaMemGetInfo(&after, &total));
    std::cout << "allocator: bytes=" << allocation_bytes << " repetitions=" << repetitions
              << " free_before=" << before << " free_after=" << after << " total=" << total << '\n';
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
            throw std::invalid_argument("Usage: runtime_test host|cuda");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
