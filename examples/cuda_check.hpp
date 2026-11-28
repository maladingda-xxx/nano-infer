#pragma once

#include "nanoinfer/cuda_check.hpp"

namespace nanoinfer::example {

using ::nanoinfer::check_cuda;

}  // namespace nanoinfer::example

#define CUDA_CHECK(operation) ::nanoinfer::example::check_cuda((operation), #operation)
