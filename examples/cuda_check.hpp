#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace nanoinfer::example {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace nanoinfer::example

#define CUDA_CHECK(operation) ::nanoinfer::example::check_cuda((operation), #operation)
