#include "../examples/cuda_check.hpp"

#include <iostream>
#include <string_view>

int main() {
    CUDA_CHECK(cudaSuccess);
    try {
        CUDA_CHECK(cudaErrorInvalidValue);
    } catch (const std::runtime_error& error) {
        const std::string expected =
            std::string("cudaErrorInvalidValue: ") + cudaGetErrorString(cudaErrorInvalidValue);
        if (std::string_view(error.what()) == expected) {
            return 0;
        }
        std::cerr << "Unexpected CUDA error text: " << error.what() << '\n';
        return 1;
    }

    std::cerr << "CUDA_CHECK accepted cudaErrorInvalidValue\n";
    return 1;
}
