#include "nanoinfer/scheduler.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

namespace py = pybind11;
using namespace nanoinfer;

std::unique_ptr<Qwen2Runtime> load(const std::string& path, const std::string& precision, int device) {
    if (precision != "fp32" && precision != "fp16") {
        throw std::invalid_argument("Precision must be fp32 or fp16");
    }
    Qwen2Checkpoint checkpoint(path);
    return std::make_unique<Qwen2Runtime>(checkpoint, Device::cuda(device),
                                         precision == "fp16" ? DType::Float16 : DType::Float32);
}

class Engine {
public:
    Engine(const std::string& root, const std::string& precision, int device, std::size_t blocks,
           std::size_t block_size, std::size_t max_active, std::size_t token_budget)
        : runtime_(load(root, precision, device)),
          scheduler_(*runtime_, {blocks, block_size, max_active, token_budget, SchedulingPolicy::ContinuousBatch}) {}

    std::uint64_t submit(std::vector<std::int64_t> tokens, std::size_t limit, double temperature,
                         std::size_t top_k, double top_p, std::uint64_t seed, std::vector<std::int64_t> stop_ids) {
        const std::lock_guard lock(mutex_);
        return scheduler_.submit(std::move(tokens), limit, false, {temperature, top_k, top_p, seed}, std::move(stop_ids));
    }

    bool cancel(std::uint64_t id) {
        const std::lock_guard lock(mutex_);
        return scheduler_.cancel(id);
    }

    auto step() {
        const std::lock_guard lock(mutex_);
        const auto events = scheduler_.step();
        std::vector<std::tuple<std::uint64_t, std::int64_t, std::optional<std::string>>> result;
        result.reserve(events.size());
        for (const auto& event : events) {
            std::optional<std::string> reason;
            if (event.finish == FinishReason::Eos) {
                reason = "stop";
            } else if (event.finish == FinishReason::Length) {
                reason = "length";
            }
            result.emplace_back(event.request_id, event.token, std::move(reason));
        }
        return result;
    }

    auto stats() {
        const std::lock_guard lock(mutex_);
        return std::make_tuple(scheduler_.pending(), scheduler_.active(), scheduler_.blocks_available(),
                               scheduler_.reserved_blocks(), runtime_->workspace_bytes());
    }

private:
    std::mutex mutex_;
    std::unique_ptr<Qwen2Runtime> runtime_;
    QwenScheduler scheduler_;
};

}  // namespace

PYBIND11_MODULE(_nanoinfer_native, module) {
    py::class_<Engine>(module, "Engine")
        .def(py::init<const std::string&, const std::string&, int, std::size_t, std::size_t,
                      std::size_t, std::size_t>(),
             py::arg("model_dir"), py::arg("dtype"), py::arg("device"), py::arg("blocks"),
             py::arg("block_size"), py::arg("max_active"), py::arg("token_budget"))
        .def("submit", &Engine::submit, py::call_guard<py::gil_scoped_release>())
        .def("cancel", &Engine::cancel, py::call_guard<py::gil_scoped_release>())
        .def("step", &Engine::step, py::call_guard<py::gil_scoped_release>())
        .def("stats", &Engine::stats, py::call_guard<py::gil_scoped_release>());
}
