#include "nanoinfer/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace nanoinfer {

Sampler::Sampler(SamplingConfig config) : config_(config), generator_(config.seed) {
    if (!std::isfinite(config_.temperature) || config_.temperature < 0.0 ||
        !(config_.top_p > 0.0 && config_.top_p <= 1.0)) {
        throw std::invalid_argument("Sampling requires a finite nonnegative temperature and 0 < top_p <= 1");
    }
}

std::int64_t Sampler::select(const float* logits, std::size_t count) {
    if (logits == nullptr || count == 0 || count > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::invalid_argument("Sampling requires a nonempty logits row");
    }
    if (greedy()) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < count && !std::isnan(logits[best]); ++i) {
            if (std::isnan(logits[i]) || logits[i] > logits[best]) {
                best = i;
            }
        }
        return static_cast<std::int64_t>(best);
    }

    if (std::any_of(logits, logits + count, [](float logit) { return !std::isfinite(logit); })) {
        throw std::invalid_argument("Temperature sampling requires finite logits");
    }
    std::vector<std::size_t> ranked(count);
    std::iota(ranked.begin(), ranked.end(), std::size_t{0});
    const auto prefer = [&](std::size_t left, std::size_t right) {
        return logits[left] == logits[right] ? left < right : logits[left] > logits[right];
    };
    const auto kept = config_.top_k == 0 ? count : std::min(config_.top_k, count);
    const bool needs_order = config_.top_p < 1.0;
    if (kept < count) {
        std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(kept), ranked.end(), prefer);
        ranked.resize(kept);
    } else if (needs_order) {
        std::sort(ranked.begin(), ranked.end(), prefer);
    }
    const double maximum = *std::max_element(logits, logits + count);
    std::vector<double> weights;
    weights.reserve(kept);
    double total = 0.0;
    for (auto id : ranked) {
        const auto weight = std::exp((static_cast<double>(logits[id]) - maximum) / config_.temperature);
        weights.push_back(weight);
        total += weight;
    }
    double truncated = 0.0;
    std::size_t limit = 0;
    const double target = total * config_.top_p;
    do {
        truncated += weights[limit++];
    } while (limit < kept && truncated < target);

    // The high 53 bits give a deterministic uniform sample in [0, 1).
    const auto sample = static_cast<double>(generator_() >> 11) * 0x1.0p-53 * truncated;
    double cumulative = 0.0;
    std::size_t selected = ranked[0];
    for (std::size_t i = 0; i < limit; ++i) {
        if (weights[i] > 0.0) {
            selected = ranked[i];
        }
        cumulative += weights[i];
        if (sample < cumulative) {
            break;
        }
    }
    return static_cast<std::int64_t>(selected);
}

}  // namespace nanoinfer
