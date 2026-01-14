#include "cuda_utils.h"
#include <cassert>
#include <cuda_pipeline.h>
#include <iostream>
#include <vector>

// Configuration
constexpr int BLOCK_SIZE = 128;
constexpr int ELEMENTS_PER_THREAD = 4;      // Each thread copies 4 integers
constexpr int DATA_SIZE = 1024 * 1024 * 64; // Total elements

// Baseline Kernel: Standard Synchronous Copy
__global__ void baseline_copy_kernel(const int *__restrict__ input,
                                     int *__restrict__ output, int n) {
  extern __shared__ int temp[];
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int idx = bid * blockDim.x * ELEMENTS_PER_THREAD + tid;

  // Load from global to shared (standard access)
  for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
    if (idx + i * blockDim.x < n) {
      temp[tid + i * blockDim.x] = input[idx + i * blockDim.x];
    }
  }

  __syncthreads();

  // Compute (trivial) to prevent optimization
  for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
    temp[tid + i * blockDim.x] += 1;
  }

  __syncthreads();

  // Store back to global
  for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
    if (idx + i * blockDim.x < n) {
      output[idx + i * blockDim.x] = temp[tid + i * blockDim.x];
    }
  }
}

// Optimized Kernel: Async Copy (cp.async)
__global__ void async_copy_kernel(const int *__restrict__ input,
                                  int *__restrict__ output, int n) {
  extern __shared__ int temp[];
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int idx = bid * blockDim.x * ELEMENTS_PER_THREAD + tid;

  cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();

  // Async Load from global to shared
  for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
    if (idx + i * blockDim.x < n) {
      // cp.async setup
      pipe.producer_acquire();
      cuda::memcpy_async(&temp[tid + i * blockDim.x],
                         &input[idx + i * blockDim.x], sizeof(int), pipe);
      pipe.producer_commit();
    }
  }

  // Wait for all copies to complete
  pipe.consumer_wait();
  __syncthreads(); // Still need syncthreads for visibility across threads if we
                   // were sharing data

  // Compute using the data now in shared memory
  for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
    temp[tid + i * blockDim.x] += 1;
  }

  __syncthreads();

  // Store back to global
  for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
    if (idx + i * blockDim.x < n) {
      output[idx + i * blockDim.x] = temp[tid + i * blockDim.x];
    }
  }
}

void launch_latency_hiding_benchmark() {
  size_t bytes = DATA_SIZE * sizeof(int);

  int *d_input;
  int *d_output;
  CHECK_CUDA_ERROR(cudaMalloc(&d_input, bytes));
  CHECK_CUDA_ERROR(cudaMalloc(&d_output, bytes));

  // Initialize data
  std::vector<int> h_input(DATA_SIZE, 1);
  CHECK_CUDA_ERROR(
      cudaMemcpy(d_input, h_input.data(), bytes, cudaMemcpyHostToDevice));
  CHECK_CUDA_ERROR(cudaMemset(d_output, 0, bytes));

  int num_blocks = (DATA_SIZE + (BLOCK_SIZE * ELEMENTS_PER_THREAD) - 1) /
                   (BLOCK_SIZE * ELEMENTS_PER_THREAD);
  size_t shared_mem_size = BLOCK_SIZE * ELEMENTS_PER_THREAD * sizeof(int);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Warmup
  LAUNCH_KERNEL(baseline_copy_kernel, num_blocks, BLOCK_SIZE, shared_mem_size,
                d_input, d_output, DATA_SIZE);

  // Measure Baseline
  cudaEventRecord(start);
  for (int i = 0; i < 10; ++i)
    LAUNCH_KERNEL(baseline_copy_kernel, num_blocks, BLOCK_SIZE, shared_mem_size,
                  d_input, d_output, DATA_SIZE);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float baseline_ms = 0;
  cudaEventElapsedTime(&baseline_ms, start, stop);

  // Measure Optimized
  cudaEventRecord(start);
  for (int i = 0; i < 10; ++i)
    LAUNCH_KERNEL(async_copy_kernel, num_blocks, BLOCK_SIZE, shared_mem_size,
                  d_input, d_output, DATA_SIZE);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float optimized_ms = 0;
  cudaEventElapsedTime(&optimized_ms, start, stop);

  std::cout << "Latency Hiding Benchmark Results (Average of 10 runs):\n";
  std::cout << "Baseline (Synchronous Load): " << baseline_ms / 10.0f
            << " ms\n";
  std::cout << "Optimized (cp.async): " << optimized_ms / 10.0f << " ms\n";
  std::cout << "Speedup: " << baseline_ms / optimized_ms << "x\n\n";

  cudaFree(d_input);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}
