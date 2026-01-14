#include "cuda_utils.h"
#include <iostream>
#include <vector>

// Configuration
constexpr int WINDOW_SIZE = 5; // Radius 2: x-2, x-1, x, x+1, x+2
constexpr int RADIUS = WINDOW_SIZE / 2;
constexpr int BLOCK_SIZE = 256;
constexpr int DATA_SIZE = 1024 * 1024 * 64;

// Baseline: Global Memory Stencil
// Reads 5 global memory locations per thread
__global__ void global_stencil_kernel(const float *__restrict__ input,
                                      float *__restrict__ output, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx >= RADIUS && idx < n - RADIUS) {
    float sum = 0.0f;
#pragma unroll
    for (int i = -RADIUS; i <= RADIUS; ++i) {
      sum += input[idx + i];
    }
    output[idx] = sum;
  }
}

// Optimized: Shared Memory Stencil
// Loads block + halo into shared memory, then computes
__global__ void shared_stencil_kernel(const float *__restrict__ input,
                                      float *__restrict__ output, int n) {
  __shared__ float temp[BLOCK_SIZE + 2 * RADIUS];

  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int s_idx = threadIdx.x + RADIUS;

  // Load main data
  if (g_idx < n) {
    temp[s_idx] = input[g_idx];
  } else {
    temp[s_idx] = 0.0f;
  }

  // Load Left Halo
  if (threadIdx.x < RADIUS) {
    int left_g_idx = g_idx - RADIUS;
    if (left_g_idx >= 0)
      temp[threadIdx.x] = input[left_g_idx];
    else
      temp[threadIdx.x] = 0.0f;
  }

  // Load Right Halo
  if (threadIdx.x >= blockDim.x - RADIUS) {
    int right_g_idx = g_idx + RADIUS;
    if (right_g_idx < n)
      temp[s_idx + RADIUS] = input[right_g_idx];
    else
      temp[s_idx + RADIUS] = 0.0f;
  }

  __syncthreads();

  if (g_idx >= RADIUS && g_idx < n - RADIUS) {
    float sum = 0.0f;
#pragma unroll
    for (int i = -RADIUS; i <= RADIUS; ++i) {
      sum += temp[s_idx + i];
    }
    output[g_idx] = sum;
  }
}

void launch_data_locality_benchmark() {
  size_t bytes = DATA_SIZE * sizeof(float);

  float *d_input;
  float *d_output;
  CHECK_CUDA_ERROR(cudaMalloc(&d_input, bytes));
  CHECK_CUDA_ERROR(cudaMalloc(&d_output, bytes));

  // Initialize with random data
  // (omitted host init for speed, using memset/kernel for mock)
  CHECK_CUDA_ERROR(cudaMemset(d_input, 1, bytes)); // Just 1s

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  int num_blocks = (DATA_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // Warmup Baseline
  LAUNCH_KERNEL(global_stencil_kernel, num_blocks, BLOCK_SIZE, 0, d_input,
                d_output, DATA_SIZE);

  // Measure Baseline
  cudaEventRecord(start);
  for (int i = 0; i < 10; ++i)
    LAUNCH_KERNEL(global_stencil_kernel, num_blocks, BLOCK_SIZE, 0, d_input,
                  d_output, DATA_SIZE);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float global_ms = 0;
  cudaEventElapsedTime(&global_ms, start, stop);

  // Warmup Optimized
  LAUNCH_KERNEL(shared_stencil_kernel, num_blocks, BLOCK_SIZE, 0, d_input,
                d_output, DATA_SIZE);

  // Measure Optimized
  cudaEventRecord(start);
  for (int i = 0; i < 10; ++i)
    LAUNCH_KERNEL(shared_stencil_kernel, num_blocks, BLOCK_SIZE, 0, d_input,
                  d_output, DATA_SIZE);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float shared_ms = 0;
  cudaEventElapsedTime(&shared_ms, start, stop);

  std::cout
      << "Data Locality (1D Stencil) Benchmark Results (Average of 10 runs):\n";
  std::cout << "Baseline (Global Memory): " << global_ms / 10.0f << " ms\n";
  std::cout << "Optimized (Shared Memory): " << shared_ms / 10.0f << " ms\n";
  std::cout << "Speedup: " << global_ms / shared_ms << "x\n\n";

  cudaFree(d_input);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}
