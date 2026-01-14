cmake_minimum_required(VERSION 3.18)
project(cuda_optimization_cc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Try to find CUDA
find_package(CUDAToolkit QUIET)

if(CUDAToolkit_FOUND)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)
    add_executable(cuda_opt
        src/main.cu
        src/latency_hiding.cu
        src/throughput.cu
        src/data_locality.cu
    )
    target_link_libraries(cuda_opt PRIVATE CUDA::cudart)
    message(STATUS "Native CUDA build enabled. Archs: ${CMAKE_CUDA_ARCHITECTURES}")
else()
    message(WARNING "CUDA Toolkit NOT found. Building in CPU Simulation Mode.")
    add_definitions(-DCPU_SIMULATION)
    
    # Treat .cu files as .cpp for simulation
    set_source_files_properties(
        src/main.cu
        src/latency_hiding.cu
        src/throughput.cu
        src/data_locality.cu
        PROPERTIES LANGUAGE CXX
    )

    add_executable(cuda_opt
        src/main.cu
        src/latency_hiding.cu
        src/throughput.cu
        src/data_locality.cu
    )
    # Link pthread if needed
    target_link_libraries(cuda_opt PRIVATE pthread)
endif()
