#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace nanoinfer {

class CudaError : public std::runtime_error {
public:
    CudaError(cudaError_t status, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status)), status_(status) {}

    cudaError_t status() const noexcept { return status_; }

private:
    cudaError_t status_;
};

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw CudaError(status, operation);
    }
}

}  // namespace nanoinfer

#define NANOINFER_CUDA_CHECK(operation) ::nanoinfer::check_cuda((operation), #operation)
