#include "nanoinfer/kv_block_allocator.hpp"

#include <iostream>
#include <random>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_allocator() {
    constexpr std::size_t count = 64;
    nanoinfer::KvBlockAllocator allocator(count);
    std::vector<nanoinfer::KvBlockAllocator::Lease> leases;
    std::mt19937 random(17);
    for (unsigned step = 0; step < 10000; ++step) {
        const auto requested = 1 + random() % 8;
        if (leases.empty() || (random() % 3) != 0) {
            const auto before = allocator.available();
            if (requested <= before) {
                leases.push_back(allocator.acquire(requested));
                require(allocator.available() == before - requested, "Lease did not reserve all blocks");
            } else {
                bool failed = false;
                try {
                    (void)allocator.acquire(requested);
                } catch (const std::runtime_error&) {
                    failed = true;
                }
                require(failed && allocator.available() == before, "A failed lease changed the free list");
            }
        } else {
            const auto index = random() % leases.size();
            const auto released = leases[index].blocks().size();
            const auto before = allocator.available();
            leases.erase(leases.begin() + static_cast<std::ptrdiff_t>(index));
            require(allocator.available() == before + released, "Releasing a lease did not return its blocks");
        }

        std::vector<bool> seen(count, false);
        std::size_t used = 0;
        for (const auto& lease : leases) {
            for (const auto block : lease.blocks()) {
                require(block >= 0 && static_cast<std::size_t>(block) < count && !seen[block],
                        "An invalid or duplicate block was allocated");
                seen[block] = true;
                ++used;
            }
        }
        require(used + allocator.available() == count, "The allocator lost a block");
    }
    leases.clear();
    require(allocator.available() == count, "The allocator leaked blocks");
    const auto first = allocator.acquire(count);
    require(first.blocks().size() == count && allocator.available() == 0, "Pools must be fully reusable");
}

}  // namespace

int main() {
    try {
        test_allocator();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
