#pragma once

#include "nanoinfer/device.hpp"

#include <cuda_runtime_api.h>

namespace nanoinfer {

class Stream {
public:
    explicit Stream(Device device);
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() noexcept;

    Device device() const noexcept { return device_; }
    cudaStream_t native_handle() const noexcept { return handle_; }
    void synchronize() const;

private:
    Device device_;
    cudaStream_t handle_ = nullptr;
};

class EventTimer {
public:
    explicit EventTimer(Device device);
    EventTimer(const EventTimer&) = delete;
    EventTimer& operator=(const EventTimer&) = delete;
    ~EventTimer() noexcept;

    void start(const Stream& stream);
    // Waits for the stop event and returns the elapsed device time in milliseconds.
    float stop(const Stream& stream);

private:
    Device device_;
    cudaEvent_t begin_ = nullptr;
    cudaEvent_t end_ = nullptr;
    cudaStream_t active_stream_ = nullptr;
};

}  // namespace nanoinfer
