#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

namespace nanoinfer {

struct SamplingConfig {
    double temperature = 0.0;
    std::size_t top_k = 0;
    double top_p = 1.0;
    std::uint64_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(SamplingConfig config = {});
    bool greedy() const noexcept { return config_.temperature == 0.0; }
    std::int64_t select(const float* logits, std::size_t count);

private:
    SamplingConfig config_;
    std::mt19937_64 generator_;
};

}  // namespace nanoinfer
