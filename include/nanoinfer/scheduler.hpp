#pragma once

#include "nanoinfer/qwen2_runtime.hpp"

namespace nanoinfer {

enum class SchedulingPolicy { Fcfs, StaticBatch, ContinuousBatch };

struct SchedulerConfig {
    std::size_t block_count;
    std::size_t block_size;
    std::size_t max_active;
    std::size_t token_budget;
    SchedulingPolicy policy = SchedulingPolicy::ContinuousBatch;
};

enum class FinishReason { None, Eos, Length };

struct GenerationEvent {
    std::uint64_t request_id;
    std::int64_t token;
    FinishReason finish;
};

// Single-threaded scheduler. Its runtime must outlive it.
class QwenScheduler {
public:
    QwenScheduler(Qwen2Runtime& runtime, SchedulerConfig config);
    ~QwenScheduler();
    QwenScheduler(const QwenScheduler&) = delete;
    QwenScheduler& operator=(const QwenScheduler&) = delete;

    std::uint64_t submit(std::vector<std::int64_t> prompt, std::size_t max_new_tokens, bool ignore_eos = false,
                         SamplingConfig sampling = {}, std::vector<std::int64_t> stop_ids = {});
    bool cancel(std::uint64_t id) noexcept;
    std::vector<GenerationEvent> step();

    std::size_t pending() const noexcept;
    std::size_t active() const noexcept;
    std::size_t blocks_available() const noexcept;
    std::size_t reserved_blocks() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nanoinfer
