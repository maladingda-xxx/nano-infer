#pragma once

#include <stdexcept>

namespace nanoinfer {

class Device {
public:
    static constexpr Device cpu() noexcept { return Device(-1); }

    static constexpr Device cuda(int index = 0) {
        if (index < 0) {
            throw std::invalid_argument("CUDA device index must be nonnegative");
        }
        return Device(index);
    }

    constexpr bool is_cuda() const noexcept { return index_ >= 0; }
    constexpr int index() const noexcept { return index_; }

    friend constexpr bool operator==(Device lhs, Device rhs) noexcept {
        return lhs.index_ == rhs.index_;
    }

    friend constexpr bool operator!=(Device lhs, Device rhs) noexcept { return !(lhs == rhs); }

private:
    explicit constexpr Device(int index) noexcept : index_(index) {}

    int index_;
};

}  // namespace nanoinfer
