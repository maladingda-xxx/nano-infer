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
    src/tensor.cpp)
target_include_directories(nanoinfer_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(nanoinfer_runtime PUBLIC cxx_std_17)
set_target_properties(nanoinfer_runtime PROPERTIES CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE ON)
target_link_libraries(nanoinfer_runtime PUBLIC CUDA::cudart)

add_library(nanoinfer_ops STATIC src/embedding.cu src/reduction.cu src/gemm.cu src/softmax.cu)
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

    add_test(NAME hello_cuda COMMAND hello_cuda)
    add_test(NAME vector_add COMMAND vector_add)
    set_tests_properties(cuda_check runtime_host embedding_host reduction_host gemm_host PROPERTIES LABELS host)
    set_tests_properties(hello_cuda vector_add runtime_cuda embedding_cuda reduction_cuda gemm_cuda softmax_cuda
        PROPERTIES LABELS gpu)
endif()
