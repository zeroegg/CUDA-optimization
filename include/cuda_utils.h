#pragma once

#include <iostream>
#include <vector>

#ifdef CPU_SIMULATION
#pragma message("CPU_SIMULATION is DEFINED")
#include "simple_cuda_mock.h"
// CPU Simulation Launch
#define LAUNCH_KERNEL(kernel, grid, block, shared, ...)                        \
  launch_kernel_cpu(grid, block, shared, kernel, ##__VA_ARGS__)
#define CHECK_CUDA_ERROR(val)

#else
#pragma message("CPU_SIMULATION is NOT defined - Using Real CUDA")
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Try to include pipeline. Requires C++ standard support (usually C++11/14+).
// If not found, compilation will fail.
#include <cuda/pipeline>
#include <cuda_pipeline.h>

#include <cooperative_groups.h>
#include <mma.h>

// Real CUDA Launch
#define LAUNCH_KERNEL(kernel, grid, block, shared, ...)                        \
  kernel<<<grid, block, shared>>>(__VA_ARGS__)

// Error Checking
// Check function must be inline to avoid multiple definition errors
#define CHECK_CUDA_ERROR(val) check((val), #val, __FILE__, __LINE__)
template <typename T>
inline void check(T err, const char *const func, const char *const file,
                  const int line) {
  if (err != cudaSuccess) {
    std::cerr << "CUDA Runtime Error at: " << file << ":" << line << std::endl;
    std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

#endif
