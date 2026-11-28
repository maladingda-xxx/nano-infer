#include "nanoinfer/cuda_execution.hpp"

#include "cuda_device_guard.hpp"

#include <stdexcept>

namespace nanoinfer {
namespace {

void require_cuda(Device device) {
    if (!device.is_cuda()) {
        throw std::invalid_argument("CUDA execution objects require a CUDA device");
    }
}

}  // namespace

Stream::Stream(Device device) : device_(device) {
    require_cuda(device_);
    const detail::CudaDeviceGuard guard(device_);
    NANOINFER_CUDA_CHECK(cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking));
}

Stream::~Stream() noexcept {
    detail::cleanup_on_device(device_, "cudaStreamDestroy", [this] { return cudaStreamDestroy(handle_); });
}

void Stream::synchronize() const {
    const detail::CudaDeviceGuard guard(device_);
    NANOINFER_CUDA_CHECK(cudaStreamSynchronize(handle_));
}

EventTimer::EventTimer(Device device) : device_(device) {
    require_cuda(device_);
    const detail::CudaDeviceGuard guard(device_);
    NANOINFER_CUDA_CHECK(cudaEventCreate(&begin_));
    try {
        NANOINFER_CUDA_CHECK(cudaEventCreate(&end_));
    } catch (...) {
        detail::report_cuda_cleanup(cudaEventDestroy(begin_), "cudaEventDestroy (start event)");
        throw;
    }
}

EventTimer::~EventTimer() noexcept {
    detail::cleanup_on_device(device_, "cudaEventDestroy (stop event)", [this] { return cudaEventDestroy(end_); });
    detail::cleanup_on_device(device_, "cudaEventDestroy (start event)", [this] { return cudaEventDestroy(begin_); });
}

void EventTimer::start(const Stream& stream) {
    if (active_stream_ != nullptr) {
        throw std::logic_error("CUDA event timer is already running");
    }
    if (stream.device() != device_) {
        throw std::invalid_argument("CUDA event timer and stream must use the same device");
    }
    const detail::CudaDeviceGuard guard(device_);
    NANOINFER_CUDA_CHECK(cudaEventRecord(begin_, stream.native_handle()));
    active_stream_ = stream.native_handle();
}

float EventTimer::stop(const Stream& stream) {
    if (active_stream_ == nullptr) {
        throw std::logic_error("CUDA event timer must be started before it is stopped");
    }
    if (stream.device() != device_ || stream.native_handle() != active_stream_) {
        throw std::invalid_argument("CUDA event timer must stop on the stream that started it");
    }
    const detail::CudaDeviceGuard guard(device_);
    NANOINFER_CUDA_CHECK(cudaEventRecord(end_, active_stream_));
    active_stream_ = nullptr;
    NANOINFER_CUDA_CHECK(cudaEventSynchronize(end_));
    float milliseconds = 0.0f;
    NANOINFER_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin_, end_));
    return milliseconds;
}

}  // namespace nanoinfer
