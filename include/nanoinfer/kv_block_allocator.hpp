#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace nanoinfer {

// Single-threaded physical slot allocator. A live lease owns its blocks exclusively.
class KvBlockAllocator {
    struct State;

public:
    class Lease {
    public:
        ~Lease();
        Lease(Lease&&) noexcept;
        Lease& operator=(Lease&&) noexcept;

        const std::vector<std::int32_t>& blocks() const noexcept { return blocks_; }

    private:
        friend class KvBlockAllocator;
        Lease(std::shared_ptr<State> state, std::vector<std::int32_t> blocks);
        void release() noexcept;

        std::shared_ptr<State> state_;
        std::vector<std::int32_t> blocks_;
    };

    explicit KvBlockAllocator(std::size_t count);
    KvBlockAllocator(const KvBlockAllocator&) = delete;
    KvBlockAllocator& operator=(const KvBlockAllocator&) = delete;

    Lease acquire(std::size_t count);
    std::size_t capacity() const noexcept;
    std::size_t available() const noexcept;

private:
    std::shared_ptr<State> state_;
};

}  // namespace nanoinfer
