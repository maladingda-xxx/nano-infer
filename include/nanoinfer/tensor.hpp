#pragma once

#include "nanoinfer/buffer.hpp"

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace nanoinfer {

enum class DType { Float32, Float16, BFloat16, Int32, Int64 };

std::size_t dtype_size(DType dtype);

class Shape {
public:
    Shape() = default;
    Shape(std::initializer_list<std::size_t> extents);
    explicit Shape(std::vector<std::size_t> extents);

    const std::vector<std::size_t>& extents() const noexcept { return extents_; }
    std::size_t rank() const noexcept { return extents_.size(); }
    std::size_t element_count() const;

    friend bool operator==(const Shape& lhs, const Shape& rhs) noexcept {
        return lhs.extents_ == rhs.extents_;
    }

    friend bool operator!=(const Shape& lhs, const Shape& rhs) noexcept { return !(lhs == rhs); }

private:
    std::vector<std::size_t> extents_;
};

class Tensor {
public:
    Tensor(Device device, DType dtype, Shape shape);
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&& other) noexcept;

    Device device() const noexcept { return storage_.device(); }
    DType dtype() const noexcept { return dtype_; }
    const Shape& shape() const noexcept { return shape_; }
    std::size_t size_bytes() const noexcept { return storage_.size_bytes(); }
    void* data() noexcept { return storage_.data(); }
    const void* data() const noexcept { return storage_.data(); }

    // Copies matching tensors and waits for the copy to finish. Callers order work on other streams.
    void copy_from(const Tensor& source);

private:
    DType dtype_;
    Shape shape_;
    Buffer storage_;
};

}  // namespace nanoinfer
