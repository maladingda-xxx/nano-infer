#include "nanoinfer/cublas_gemm.hpp"

#include "cuda_device_guard.hpp"
#include "gemm_launcher.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace nanoinfer {
namespace {

void check_cublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusName(status));
    }
}

void destroy_handle(cublasHandle_t handle) noexcept {
    const auto status = cublasDestroy(handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "NanoInfer cuBLAS cleanup: cublasDestroy: %s\n", cublasGetStatusName(status));
    }
}

}  // namespace

CublasGemm::CublasGemm(const Stream& stream) : stream_(stream) {
    const detail::CudaDeviceGuard guard(stream_.device());
    check_cublas(cublasCreate(&handle_), "cublasCreate");
    try {
        check_cublas(cublasSetStream(handle_, stream_.native_handle()), "cublasSetStream");
        check_cublas(cublasSetMathMode(handle_, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "cublasSetMathMode");
    } catch (...) {
        destroy_handle(handle_);
        throw;
    }
}

CublasGemm::~CublasGemm() noexcept {
    try {
        const detail::CudaDeviceGuard guard(stream_.device());
        destroy_handle(handle_);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "NanoInfer cuBLAS cleanup: %s\n", error.what());
    }
}

void CublasGemm::run(const Tensor& input, const Tensor& weights, Tensor& output) const {
    const auto device = stream_.device();
    const auto dims = detail::check_gemm_tensors(input, weights, output, device);
    const auto bytes = static_cast<int>(dtype_size(input.dtype()));
    if (!detail::prepare_gemm(input.data(), weights.data(), output.data(), dims, bytes, device, stream_.native_handle())) {
        return;
    }

    const detail::CudaDeviceGuard guard(device);
    const auto type = input.dtype() == DType::Float16 ? CUDA_R_16F : CUDA_R_32F;
    const auto m = static_cast<int>(dims.rows);
    const auto n = static_cast<int>(dims.columns);
    const auto k = static_cast<int>(dims.inner);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    // Column-major views compute Y.T = W @ X.T directly into Y's storage.
    check_cublas(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                             &alpha, weights.data(), type, k, input.data(), type, k,
                             &beta, output.data(), type, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx");
}

}  // namespace nanoinfer
