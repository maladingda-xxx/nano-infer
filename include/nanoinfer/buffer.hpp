#pragma once

#include "nanoinfer/device.hpp"

#include <cstddef>
#include <memory>

namespace nanoinfer {

// Owns a byte allocation. Borrowed pointers remain valid while their storage is owned.
class Buffer {
public:
    Buffer(Device device, std::size_t size_bytes);
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(Buffer&&) noexcept = default;

    Device device() const noexcept { return data_.get_deleter().device; }
    std::size_t size_bytes() const noexcept { return data_ ? size_bytes_ : 0; }
    void* data() noexcept { return data_.get(); }
    const void* data() const noexcept { return data_.get(); }

private:
    struct Deleter {
        Device device;
        void operator()(void* pointer) const noexcept;
    };

    std::size_t size_bytes_;
    std::unique_ptr<void, Deleter> data_;
};

}  // namespace nanoinfer
