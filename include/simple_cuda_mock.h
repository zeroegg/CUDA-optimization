#pragma once

#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

// Enable CPU simulation
#define CPU_SIMULATION

// Types
struct dim3 {
  unsigned int x, y, z;
  dim3(unsigned int x = 1, unsigned int y = 1, unsigned int z = 1)
      : x(x), y(y), z(z) {}
};

struct float3 {
  float x, y, z;
};

// Use float for half on CPU for simplicity
using half = float;
float __half2float(half h) { return h; }

// Errors
enum cudaError_t { cudaSuccess = 0 };

const char *cudaGetErrorString(cudaError_t error) { return "Success"; }

// Qualifiers
#define __global__
#define __device__
#define __host__
#define __shared__ static thread_local
#define __restrict__

// Mock Global Variables (Thread Local for simulation)
// Note: This is a simplification. Real shared/global memory behavior is hard to
// mock perfectly. For benchmarks that pass pointers, we just use standard C++
// pointers.

// Mock CUDA Runtime
inline cudaError_t cudaMalloc(void **devPtr, size_t size) {
  *devPtr = malloc(size);
  return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void *dst, const void *src, size_t count,
                              int kind) {
  memcpy(dst, src, count);
  return cudaSuccess;
}

inline cudaError_t cudaMemset(void *devPtr, int value, size_t count) {
  memset(devPtr, value, count);
  return cudaSuccess;
}

inline cudaError_t cudaFree(void *devPtr) {
  free(devPtr);
  return cudaSuccess;
}

// Events
using cudaEvent_t = int;
inline cudaError_t cudaEventCreate(cudaEvent_t *event) {
  *event = 0;
  return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t event) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start,
                                        cudaEvent_t end) {
  *ms = 1.0f; // Mock 1ms
  return cudaSuccess;
}

// Memory Copy Types
#define cudaMemcpyHostToDevice 0
#define cudaMemcpyDeviceToHost 1

// Kernel Launch Mock
// This macro transforms <<<grid, block>>> syntax into a function call loop
// Limitation: Does not support parallel execution truly, just serial loop.
// For "Verification", strictly correct logic is what matters.

// We need to store kernel parameters to call them.
// A comprehensive mock usually defines a launcher function.
// Since we can't change the <<< >>> syntax easily in C++, we have to use a
// macro REPLACEMENT in the source files if we want to compile with g++. OR we
// rely on the fact that we will change the source code to use a macro
// `LAUNCH_KERNEL`.

struct dim3_mock {
  unsigned int x, y, z;
};

// Thread/Block Identity
// We used thread_local to simulate these accessible globals
namespace cpu_sim {
inline thread_local dim3 threadIdx;
inline thread_local dim3 blockIdx;
inline thread_local dim3 blockDim;
inline thread_local dim3 gridDim;
inline thread_local int warpSize = 32;
} // namespace cpu_sim

using namespace cpu_sim;

// Synchronization
inline void __syncthreads() {}

// Simulation Launcher
template <typename F, typename... Args>
void launch_kernel_cpu(dim3 grid, dim3 block, size_t shared_mem, F kernel,
                       Args... args) {
  // Serial execution loop
  gridDim = grid;
  blockDim = block;

  for (unsigned int bz = 0; bz < grid.z; ++bz) {
    for (unsigned int by = 0; by < grid.y; ++by) {
      for (unsigned int bx = 0; bx < grid.x; ++bx) {
        blockIdx = {bx, by, bz};
        for (unsigned int tz = 0; tz < block.z; ++tz) {
          for (unsigned int ty = 0; ty < block.y; ++ty) {
            for (unsigned int tx = 0; tx < block.x; ++tx) {
              threadIdx = {tx, ty, tz};
              kernel(args...);
            }
          }
        }
      }
    }
  }
}

// Mock cp.async pipeline
namespace cuda {
struct pipeline {
  void producer_acquire() {}
  void producer_commit() {}
  void consumer_wait() {}
};
struct thread_scope_thread {};
inline pipeline make_pipeline() { return pipeline(); }

inline void memcpy_async(void *dst, const void *src, size_t size,
                         pipeline &pipe) {
  memcpy(dst, src, size);
}
} // namespace cuda

// Mock WMMA
namespace nvcuda {
namespace wmma {
enum layout_t { row_major, col_major };
enum mem_row_major { mem_row_major }; // naming match
enum mem_col_major { mem_col_major };

struct matrix_a {};
struct matrix_b {};
struct accumulator {};

template <typename Use, int m, int n, int k, typename T, typename Layout = void>
struct fragment {
  T x[m * n]; // simplified storage
};

template <typename Use, int m, int n, int k, typename T>
void fill_fragment(fragment<Use, m, n, k, T> &f, T val) {
  for (int i = 0; i < m * n; ++i)
    f.x[i] = val;
}

template <typename Use, int m, int n, int k, typename T, typename Layout>
void load_matrix_sync(fragment<Use, m, n, k, T, Layout> &f, const T *p,
                      int ldm) {
  // Mock load - just fills with some value or tries to read
  // Reading logic is complex without proper layout.
  // For mock, we just say we loaded.
}

template <typename Use, int m, int n, int k, typename T, typename Layout>
void store_matrix_sync(T *p, const fragment<Use, m, n, k, T, Layout> &f,
                       int ldm, int layout_type) {
  // Mock store
}

template <typename T, typename Layout = void>
void mma_sync(fragment<accumulator, 16, 16, 16, float> &d,
              const fragment<matrix_a, 16, 16, 16, half, Layout> &a,
              const fragment<matrix_b, 16, 16, 16, half, void> &b,
              const fragment<accumulator, 16, 16, 16, float> &c) {
  // Mock computation
}
} // namespace wmma
} // namespace nvcuda
