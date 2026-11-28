#include "device_buffer.hpp"

#include <iostream>

namespace {

__global__ void write_marker(int* output) {
    *output = 42;
}

}  // namespace

int main() {
    try {
        cudaDeviceProp device{};
        CUDA_CHECK(cudaGetDeviceProperties(&device, 0));

        auto device_marker = nanoinfer::example::allocate_device<int>(1);
        CUDA_CHECK(cudaMemset(device_marker.get(), 0, sizeof(int)));
        write_marker<<<1, 1>>>(device_marker.get());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int marker = 0;
        CUDA_CHECK(cudaMemcpy(&marker, device_marker.get(), sizeof(marker), cudaMemcpyDeviceToHost));
        if (marker != 42) {
            throw std::runtime_error("GPU marker mismatch: " + std::to_string(marker));
        }

        std::cout << "Hello CUDA from " << device.name << " (SM "
                  << device.major << '.' << device.minor << ")\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hello_cuda: " << error.what() << '\n';
        return 1;
    }
}
