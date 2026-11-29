#include "nanoinfer/scheduler.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {

using namespace nanoinfer;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void compare_policies(Qwen2Runtime& runtime) {
    const std::array<std::vector<std::int64_t>, 9> prompts{
        std::vector<std::int64_t>{1, 4, 7}, {1}, {9, 10}, {5, 3, 2, 1}, {7, 6, 3},
        {1, 2, 3, 4, 5}, {10, 9, 8}, {5, 8}, {4, 9, 5, 8},
    };
    std::vector<std::vector<std::int64_t>> expected;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        expected.push_back(runtime.generate_cached(prompts[i], i % 4 + 2, nullptr, true));
    }
    for (const auto policy : {SchedulingPolicy::Fcfs, SchedulingPolicy::StaticBatch, SchedulingPolicy::ContinuousBatch}) {
        constexpr std::size_t pool_blocks = 64;
        QwenScheduler scheduler(runtime, {pool_blocks, 2, 8, 32, policy});
        std::map<std::uint64_t, std::size_t> requests;
        std::map<std::uint64_t, std::vector<std::int64_t>> samples;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            requests.emplace(scheduler.submit(prompts[i], i % 4 + 2, true), i);
        }
        std::size_t maximum = 0;
        while (scheduler.active() || scheduler.pending()) {
            const auto events = scheduler.step();
            require(!events.empty(), "Scheduler stopped advancing");
            maximum = std::max(maximum, events.size());
            for (const auto& event : events) {
                samples[event.request_id].push_back(event.token);
                if (event.finish != FinishReason::None) {
                    require(event.finish == FinishReason::Length &&
                            samples[event.request_id] == expected[requests.at(event.request_id)],
                            "A scheduler output differs from serial generation");
                    requests.erase(event.request_id);
                }
            }
        }
        require(requests.empty() && scheduler.blocks_available() == pool_blocks && scheduler.reserved_blocks() == 0,
                "Request completion leaked scheduler reservations or pages");
        require(maximum == (policy == SchedulingPolicy::Fcfs ? 1 : 8), "Unexpected target batch width");
    }
}

void check_cancel(Qwen2Runtime& runtime) {
    QwenScheduler scheduler(runtime, {3, 2, 2, 8, SchedulingPolicy::ContinuousBatch});
    const auto first = scheduler.submit({1, 4}, 3, true);
    const auto second = scheduler.submit({4, 1}, 3, true);
    const auto queued = scheduler.submit({5}, 2, true);
    const auto tick = scheduler.step();
    require(tick.size() == 1 && tick[0].request_id == first && scheduler.pending() == 2,
            "Block pressure did not hold the second request");
    require(scheduler.cancel(queued) && scheduler.cancel(first) && !scheduler.cancel(first),
            "Queued or running cancellation failed");
    require(scheduler.blocks_available() == 3 && scheduler.reserved_blocks() == 0, "Cancellation leaked blocks");
    std::vector<std::int64_t> actual;
    while (scheduler.pending() || scheduler.active()) {
        const auto events = scheduler.step();
        require(events.size() == 1 && events[0].request_id == second, "Cancellation affected the survivor");
        actual.push_back(events[0].token);
    }
    require(actual == runtime.generate_cached({4, 1}, 3, nullptr, true), "Survivor logits changed after cancellation");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3 || (std::string_view(argv[2]) != "fp32" && std::string_view(argv[2]) != "fp16" &&
                          std::string_view(argv[2]) != "bf16")) {
            throw std::invalid_argument("Usage: scheduler_test MODEL_DIR fp32|fp16|bf16");
        }
        Qwen2Checkpoint checkpoint(argv[1]);
        const auto dtype = std::string_view(argv[2]) == "fp32" ? DType::Float32
                         : std::string_view(argv[2]) == "bf16" ? DType::BFloat16
                                                               : DType::Float16;
        Qwen2Runtime runtime(checkpoint, Device::cuda(), dtype);
        compare_policies(runtime);
        check_cancel(runtime);
        std::cout << "Mixed-length batching, cancellation and pool pressure passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
