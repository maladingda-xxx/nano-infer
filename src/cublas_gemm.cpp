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
    const auto dims = detail::check_gemm_tensors(input, weights, output, stream_.device());
    run(input.data(), weights.data(), output.data(), dims.rows, dims.columns, dims.inner, input.dtype());
}

void CublasGemm::run(const void* input, const void* weights, void* output, std::size_t rows, std::size_t columns,
                     std::size_t inner, DType dtype, bool fp32_output) const {
    if (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16) {
        throw std::invalid_argument("cuBLAS GEMM requires FP32, FP16 or BF16 inputs");
    }
    const auto device = stream_.device();
    const auto bytes = static_cast<int>(dtype_size(fp32_output ? DType::Float32 : dtype));
    if (!detail::prepare_gemm(input, weights, output, {rows, columns, inner}, bytes, device, stream_.native_handle())) {
        return;
    }

    const detail::CudaDeviceGuard guard(device);
    const auto type = dtype == DType::Float32 ? CUDA_R_32F
                    : dtype == DType::Float16 ? CUDA_R_16F
                                              : CUDA_R_16BF;
    const auto out_type = fp32_output ? CUDA_R_32F : type;
    const auto m = static_cast<int>(rows);
    const auto n = static_cast<int>(columns);
    const auto k = static_cast<int>(inner);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    // Column-major views compute Y.T = W @ X.T directly into Y's storage.
    check_cublas(cublasGemmEx(handle_, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                             &alpha, weights, type, k, input, type, k,
                             &beta, output, out_type, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx");
}

}  // namespace nanoinfer
