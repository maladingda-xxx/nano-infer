cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures for NanoInfer")
endif()

project(NanoInfer LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
include(CTest)

add_library(nanoinfer_runtime STATIC
    src/buffer.cpp
    src/cuda_execution.cpp
    src/kv_block_allocator.cpp
    src/sampling.cpp
    src/tensor.cpp)
target_include_directories(nanoinfer_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(nanoinfer_runtime PUBLIC cxx_std_17)
set_target_properties(nanoinfer_runtime PROPERTIES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE ON)
target_link_libraries(nanoinfer_runtime PUBLIC CUDA::cudart)

add_library(nanoinfer_ops STATIC
    src/embedding.cu
    src/reduction.cu
    src/gemm.cu
    src/softmax.cu
    src/transformer_ops.cu
    src/attention.cu)
target_link_libraries(nanoinfer_ops PUBLIC nanoinfer_runtime)
set_target_properties(nanoinfer_ops PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    CUDA_EXTENSIONS NO)

add_library(nanoinfer_cuda SHARED src/cuda_bridge.cpp)
target_link_libraries(nanoinfer_cuda PRIVATE nanoinfer_ops)
set_target_properties(nanoinfer_cuda PROPERTIES CXX_EXTENSIONS NO)

add_library(nanoinfer_cublas STATIC src/cublas_gemm.cpp)
target_link_libraries(nanoinfer_cublas PUBLIC nanoinfer_ops CUDA::cublas)
set_target_properties(nanoinfer_cublas PROPERTIES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE ON)

add_library(nanoinfer_qwen_checkpoint STATIC src/qwen2_checkpoint.cpp)
target_link_libraries(nanoinfer_qwen_checkpoint PUBLIC nanoinfer_runtime)
set_target_properties(nanoinfer_qwen_checkpoint PROPERTIES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE ON)

add_executable(inspect_checkpoint examples/inspect_checkpoint.cpp)
target_link_libraries(inspect_checkpoint PRIVATE nanoinfer_qwen_checkpoint)
set_target_properties(inspect_checkpoint PROPERTIES CXX_EXTENSIONS NO)

add_library(nanoinfer_qwen_runtime STATIC src/qwen2_runtime.cpp src/qwen2_kernels.cu src/scheduler.cpp)
target_link_libraries(nanoinfer_qwen_runtime PUBLIC nanoinfer_qwen_checkpoint nanoinfer_cublas)
set_target_properties(nanoinfer_qwen_runtime PROPERTIES CXX_EXTENSIONS NO CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO POSITION_INDEPENDENT_CODE ON)

add_executable(qwen_native examples/qwen_native.cpp)
target_link_libraries(qwen_native PRIVATE nanoinfer_qwen_runtime)
set_target_properties(qwen_native PROPERTIES CXX_EXTENSIONS NO)

add_executable(qwen_batch examples/qwen_batch.cpp)
target_link_libraries(qwen_batch PRIVATE nanoinfer_qwen_runtime)
set_target_properties(qwen_batch PROPERTIES CXX_EXTENSIONS NO)

add_executable(qwen_chat examples/qwen_chat.cpp)
target_link_libraries(qwen_chat PRIVATE nanoinfer_qwen_runtime)
set_target_properties(qwen_chat PROPERTIES CXX_EXTENSIONS NO)

option(NANOINFER_BUILD_PYTHON "Build the native Python SDK extension" OFF)
if(NANOINFER_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_nanoinfer_native src/python_bindings.cpp)
    target_link_libraries(_nanoinfer_native PRIVATE nanoinfer_qwen_runtime)
    set_target_properties(_nanoinfer_native PROPERTIES CXX_EXTENSIONS NO)
endif()

foreach(example IN ITEMS hello_cuda vector_add)
    add_executable(${example} examples/${example}.cu)
    target_include_directories(${example} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    set_target_properties(${example} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
        CUDA_EXTENSIONS NO)
endforeach()

if(BUILD_TESTING)
    add_executable(cuda_check_test tests/cuda_check_test.cpp)
    target_compile_features(cuda_check_test PRIVATE cxx_std_17)
    set_target_properties(cuda_check_test PROPERTIES CXX_EXTENSIONS NO)
    target_link_libraries(cuda_check_test PRIVATE nanoinfer_runtime)
    add_test(NAME cuda_check COMMAND cuda_check_test)

    add_executable(runtime_test tests/runtime_test.cpp)
    target_link_libraries(runtime_test PRIVATE nanoinfer_runtime)
    set_target_properties(runtime_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME runtime_host COMMAND runtime_test host)
    add_test(NAME runtime_cuda COMMAND runtime_test cuda)

    add_executable(embedding_test tests/embedding_test.cpp)
    target_link_libraries(embedding_test PRIVATE nanoinfer_ops)
    set_target_properties(embedding_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME embedding_host COMMAND embedding_test host)
    add_test(NAME embedding_cuda COMMAND embedding_test cuda)

    add_executable(reduction_test tests/reduction_test.cpp)
    target_link_libraries(reduction_test PRIVATE nanoinfer_ops)
    set_target_properties(reduction_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME reduction_host COMMAND reduction_test host)
    add_test(NAME reduction_cuda COMMAND reduction_test cuda)

    add_executable(gemm_test tests/gemm_test.cpp)
    target_link_libraries(gemm_test PRIVATE nanoinfer_cublas)
    set_target_properties(gemm_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME gemm_host COMMAND gemm_test host)
    add_test(NAME gemm_cuda COMMAND gemm_test cuda)

    add_executable(softmax_test tests/softmax_test.cpp)
    target_link_libraries(softmax_test PRIVATE nanoinfer_ops)
    set_target_properties(softmax_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME softmax_cuda COMMAND softmax_test)

    add_executable(transformer_ops_test tests/transformer_ops_test.cpp)
    target_link_libraries(transformer_ops_test PRIVATE nanoinfer_ops)
    set_target_properties(transformer_ops_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME transformer_ops_cuda COMMAND transformer_ops_test)

    add_executable(kv_cache_test tests/kv_cache_test.cpp)
    target_link_libraries(kv_cache_test PRIVATE nanoinfer_qwen_runtime)
    set_target_properties(kv_cache_test PROPERTIES CXX_EXTENSIONS NO)

    add_executable(scheduler_test tests/scheduler_test.cpp)
    target_link_libraries(scheduler_test PRIVATE nanoinfer_qwen_runtime)
    set_target_properties(scheduler_test PROPERTIES CXX_EXTENSIONS NO)

    add_executable(kv_block_allocator_test tests/kv_block_allocator_test.cpp)
    target_link_libraries(kv_block_allocator_test PRIVATE nanoinfer_runtime)
    set_target_properties(kv_block_allocator_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME kv_block_allocator_host COMMAND kv_block_allocator_test)

    add_executable(sampling_test tests/sampling_test.cpp)
    target_link_libraries(sampling_test PRIVATE nanoinfer_runtime)
    set_target_properties(sampling_test PROPERTIES CXX_EXTENSIONS NO)
    add_test(NAME sampling_host COMMAND sampling_test)

    add_test(NAME hello_cuda COMMAND hello_cuda)
    add_test(NAME vector_add COMMAND vector_add)
    set_tests_properties(cuda_check runtime_host embedding_host reduction_host gemm_host kv_block_allocator_host sampling_host
        PROPERTIES LABELS host)
    set_tests_properties(hello_cuda vector_add runtime_cuda embedding_cuda reduction_cuda gemm_cuda softmax_cuda
        transformer_ops_cuda PROPERTIES LABELS gpu)
endif()
