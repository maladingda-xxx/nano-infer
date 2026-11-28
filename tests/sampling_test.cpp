#include "nanoinfer/sampling.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool result, const char* message) {
    if (!result) {
        throw std::runtime_error(message);
    }
}

void check_sampling() {
    using nanoinfer::Sampler;
    const std::array logits{10000.0f, 9999.0f, 9998.0f, -10000.0f};
    Sampler greedy;
    const std::array ties{5.0f, 5.0f, 1.0f};
    require(greedy.select(ties.data(), ties.size()) == 0, "Greedy did not select the first tie");
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array nonfinite{1.0f, nan, nan};
    require(greedy.select(nonfinite.data(), nonfinite.size()) == 1, "Greedy did not select the first NaN");

    Sampler first({0.7, 2, 1.0, 17});
    Sampler second({0.7, 2, 1.0, 17});
    Sampler nucleus({1.0, 0, 0.5, 25});
    Sampler top_one({1.0, 1, 1.0, 25});
    bool saw_second = false;
    for (std::size_t i = 0; i < 100; ++i) {
        const auto id = first.select(logits.data(), logits.size());
        require(id < 2 && id == second.select(logits.data(), logits.size()), "Seed or top-k was ignored");
        saw_second = saw_second || id == 1;
        require(nucleus.select(logits.data(), logits.size()) == 0, "Top-p exceeded the nucleus");
        require(top_one.select(logits.data(), logits.size()) == 0, "Top-1 differs from the maximum");
    }
    require(saw_second, "Temperature sampling never sampled the second logit");

    bool rejected = false;
    try {
        (void)first.select(nonfinite.data(), nonfinite.size());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Temperature sampling accepted a nonfinite distribution");
    require(first.select(logits.data(), logits.size()) == second.select(logits.data(), logits.size()),
            "Rejected distribution advanced the seed");
}

}  // namespace

int main() {
    try {
        check_sampling();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
