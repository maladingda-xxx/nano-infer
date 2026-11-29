#include "nanoinfer/scheduler.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

template <typename T>
T number(std::string_view text) {
    T result{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument("Invalid integer: " + std::string(text));
    }
    return result;
}

nanoinfer::SchedulingPolicy policy(std::string_view value) {
    using nanoinfer::SchedulingPolicy;
    if (value == "fcfs") {
        return SchedulingPolicy::Fcfs;
    }
    if (value == "static") {
        return SchedulingPolicy::StaticBatch;
    }
    if (value == "continuous") {
        return SchedulingPolicy::ContinuousBatch;
    }
    throw std::invalid_argument("Scheduler policy must be fcfs, static or continuous");
}

const char* finish_reason(nanoinfer::FinishReason value) {
    using nanoinfer::FinishReason;
    if (value == FinishReason::Eos) {
        return "\"stop\"";
    }
    if (value == FinishReason::Length) {
        return "\"length\"";
    }
    return "null";
}

std::size_t read_requests(nanoinfer::QwenScheduler& scheduler) {
    std::size_t count = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string value;
        if (!(input >> value)) {
            continue;
        }
        const auto limit = number<std::size_t>(value);
        std::vector<std::int64_t> prompt;
        while (input >> value) {
            prompt.push_back(number<std::int64_t>(value));
        }
        scheduler.submit(std::move(prompt), limit);
        ++count;
    }
    if (!std::cin.eof() || count == 0) {
        throw std::invalid_argument("Expected at least one tokenized input request");
    }
    return count;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        using namespace nanoinfer;
        if (argc != 8) {
            throw std::invalid_argument(
                "Usage: qwen_batch MODEL_DIR fp32|fp16|bf16 POLICY BLOCKS BLOCK_SIZE MAX_ACTIVE TOKEN_BUDGET\n"
                "Each stdin line is MAX_NEW_TOKENS followed by whitespace-separated input token IDs");
        }
        const std::string_view precision = argv[2];
        if (precision != "fp32" && precision != "fp16" && precision != "bf16") {
            throw std::invalid_argument("Precision must be fp32, fp16 or bf16");
        }
        const SchedulerConfig config{
            number<std::size_t>(argv[4]), number<std::size_t>(argv[5]), number<std::size_t>(argv[6]),
            number<std::size_t>(argv[7]), policy(argv[3]),
        };
        Qwen2Checkpoint checkpoint(argv[1]);
        const auto dtype = precision == "fp32" ? DType::Float32
                         : precision == "bf16" ? DType::BFloat16
                                               : DType::Float16;
        Qwen2Runtime runtime(checkpoint, Device::cuda(), dtype);
        QwenScheduler scheduler(runtime, config);
        const auto requests = read_requests(scheduler);
        const auto elapsed_ms = [](std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        const auto start = std::chrono::steady_clock::now();
        std::size_t steps = 0;
        std::size_t tokens = 0;
        std::size_t peak_batch = 0;
        while (scheduler.active() || scheduler.pending()) {
            const auto events = scheduler.step();
            if (events.empty()) {
                throw std::logic_error("Qwen scheduler did not advance");
            }
            ++steps;
            tokens += events.size();
            peak_batch = std::max(peak_batch, events.size());
            const auto step_ms = elapsed_ms(start);
            for (const auto& event : events) {
                std::cout << "{\"request_id\":" << event.request_id << ",\"token\":" << event.token
                          << ",\"finish_reason\":" << finish_reason(event.finish) << ",\"step\":" << steps
                          << ",\"batch_size\":" << events.size() << ",\"elapsed_ms\":" << step_ms << "}\n";
            }
        }
        const auto wall = elapsed_ms(start);
        std::cout.flush();
        if (!std::cout) {
            throw std::runtime_error("Could not write batch output");
        }
        std::cerr << "{\"requests\":" << requests << ",\"tokens\":" << tokens << ",\"steps\":" << steps
                  << ",\"peak_batch\":" << peak_batch << ",\"wall_ms\":" << wall
                  << ",\"tokens_per_second\":" << tokens * 1000.0 / wall
                  << ",\"workspace_bytes\":" << runtime.workspace_bytes() << "}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
