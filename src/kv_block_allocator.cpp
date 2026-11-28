#include "nanoinfer/kv_block_allocator.hpp"

#include <limits>
#include <stdexcept>

namespace nanoinfer {

struct KvBlockAllocator::State {
    explicit State(std::size_t count) : capacity(count) {
        if (count == 0 || count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("KV pool block count must be positive and fit INT32");
        }
        available.reserve(count);
        for (std::size_t i = count; i > 0; --i) {
            available.push_back(static_cast<std::int32_t>(i - 1));
        }
    }

    std::size_t capacity;
    std::vector<std::int32_t> available;
};

KvBlockAllocator::Lease::Lease(std::shared_ptr<State> state, std::vector<std::int32_t> blocks)
    : state_(std::move(state)), blocks_(std::move(blocks)) {}

KvBlockAllocator::Lease::~Lease() { release(); }
KvBlockAllocator::Lease::Lease(Lease&&) noexcept = default;
KvBlockAllocator::Lease& KvBlockAllocator::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        release();
        state_ = std::move(other.state_);
        blocks_ = std::move(other.blocks_);
    }
    return *this;
}

void KvBlockAllocator::Lease::release() noexcept {
    if (state_) {
        auto& available = state_->available;
        for (auto block = blocks_.rbegin(); block != blocks_.rend(); ++block) {
            available.push_back(*block);
        }
    }
}

KvBlockAllocator::KvBlockAllocator(std::size_t count) : state_(std::make_shared<State>(count)) {}

KvBlockAllocator::Lease KvBlockAllocator::acquire(std::size_t count) {
    auto& free = state_->available;
    if (count > free.size()) {
        throw std::runtime_error("KV block pool is exhausted");
    }
    std::vector<std::int32_t> blocks(free.rbegin(), free.rbegin() + static_cast<std::ptrdiff_t>(count));
    free.resize(free.size() - count);
    return Lease(state_, std::move(blocks));
}

std::size_t KvBlockAllocator::capacity() const noexcept { return state_->capacity; }
std::size_t KvBlockAllocator::available() const noexcept { return state_->available.size(); }

}  // namespace nanoinfer
