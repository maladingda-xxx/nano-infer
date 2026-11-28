cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures for NanoInfer")
endif()

project(NanoInfer LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
include(CTest)

foreach(example IN ITEMS hello_cuda vector_add)
    add_executable(${example} examples/${example}.cu)
    set_target_properties(${example} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
        CUDA_EXTENSIONS NO)
endforeach()

if(BUILD_TESTING)
    add_executable(cuda_check_test tests/cuda_check_test.cpp)
    target_compile_features(cuda_check_test PRIVATE cxx_std_17)
    set_target_properties(cuda_check_test PROPERTIES CXX_EXTENSIONS NO)
    target_link_libraries(cuda_check_test PRIVATE CUDA::cudart)
    add_test(NAME cuda_check COMMAND cuda_check_test)

    add_test(NAME hello_cuda COMMAND hello_cuda)
    add_test(NAME vector_add COMMAND vector_add)
    set_tests_properties(hello_cuda vector_add PROPERTIES LABELS gpu)
endif()
