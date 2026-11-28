#pragma once

#include "nanoinfer/gemm.hpp"

#include <cublas_v2.h>

namespace nanoinfer {

// A reusable cuBLAS handle bound to a fixed stream. The stream must outlive it.
class CublasGemm {
public:
    explicit CublasGemm(const Stream& stream);
    CublasGemm(const Stream&&) = delete;
    CublasGemm(const CublasGemm&) = delete;
    CublasGemm& operator=(const CublasGemm&) = delete;
    ~CublasGemm() noexcept;

    // Same tensor and lifetime contract as nanoinfer::gemm.
    void run(const Tensor& input, const Tensor& weights, Tensor& output) const;

    // Workspace entry point for same-dtype contiguous inputs. Output uses the
    // input dtype unless fp32_output is true. Buffers are owned by the caller.
    void run(const void* input, const void* weights, void* output, std::size_t rows, std::size_t columns,
             std::size_t inner, DType dtype, bool fp32_output = false) const;

private:
    const Stream& stream_;
    cublasHandle_t handle_ = nullptr;
};

}  // namespace nanoinfer
