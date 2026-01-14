#include "cuda_utils.h"
#include <iostream>
#include <vector>

using namespace nvcuda;

// Configuration
constexpr int M = 16 * 16;
constexpr int N = 16 * 16;
constexpr int K = 16 * 16;

// Baseline: Naive GEMM
__global__ void naive_gemm(const half *a, const half *b, float *c, int m, int n,
                           int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < m && col < n) {
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) {
      acc += __half2float(a[row * k + i]) * __half2float(b[i * n + col]);
    }
    c[row * n + col] = acc;
  }
}

// Optimized: Tensor Core GEMM (WMMA)
__global__ void wmma_gemm(const half *a, const half *b, float *c, int m, int n,
                          int k) {
  // Tile size 16x16x16
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>
      b_frag; // Simplified layout assumption
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

  int lda = k;
  int ldb = n;
  int ldc = n;

  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = blockIdx.y * blockDim.y + threadIdx.y;

  // A simplified example processing one tile per warp for demonstration
  // Real implementation would loop over tiles

  // Initialize accumulator
  wmma::fill_fragment(c_frag, 0.0f);

  // Loop over k
  for (int i = 0; i < k; i += 16) {
    // Load data
    // Note: Coordinates calculation is simplified and hardcoded for this
    // specific example size ideally we map threads to tiles properly. For this
    // benchmark we assume grid covers the matrix perfectly with 1 warp per tile

    // Let's stick to a single tile for the simplest correct usage demonstration
    int aRow = 0;
    int aCol = i;
    int bRow = i;
    int bCol = 0;

    if (threadIdx.x < warpSize) { // Only first warp acts as example
      wmma::load_matrix_sync(a_frag, a + aRow * lda + aCol, lda);
      wmma::load_matrix_sync(b_frag, b + bRow * ldb + bCol, ldb);
      wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
  }

  if (threadIdx.x < warpSize) {
    wmma::store_matrix_sync(c, c_frag, ldc, wmma::mem_row_major);
  }
}

// Helper for proper WMMA kernel meant for the benchmark size
__global__ void wmma_example(half *a, half *b, float *c, int m, int n, int k) {
  // 1 Warp per 16x16 output tile
  int warpId = threadIdx.x / 32;
  int warpRow = blockIdx.y * (blockDim.x / 32) + warpId;
  int warpCol = blockIdx.x; // naive mapping

  if (warpRow >= m / 16 || warpCol >= n / 16)
    return;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

  wmma::fill_fragment(c_frag, 0.0f);

  for (int i = 0; i < k; i += 16) {
    wmma::load_matrix_sync(a_frag, a + (warpRow * 16) * k + i, k);
    wmma::load_matrix_sync(b_frag, b + i * n + (warpCol * 16), n);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }

  wmma::store_matrix_sync(c + (warpRow * 16) * n + (warpCol * 16), c_frag, n,
                          wmma::mem_row_major);
}

void launch_throughput_benchmark() {
  int m = 1024;
  int n = 1024;
  int k = 1024;
  size_t size_a = m * k * sizeof(half);
  size_t size_b = k * n * sizeof(half);
  size_t size_c = m * n * sizeof(float);

  half *d_a, *d_b;
  float *d_c;
  CHECK_CUDA_ERROR(cudaMalloc(&d_a, size_a));
  CHECK_CUDA_ERROR(cudaMalloc(&d_b, size_b));
  CHECK_CUDA_ERROR(cudaMalloc(&d_c, size_c));

  // Prepare data (omitted initialization details for brevity, assumed
  // zero/random)
  CHECK_CUDA_ERROR(cudaMemset(d_a, 1, size_a));
  CHECK_CUDA_ERROR(cudaMemset(d_b, 1, size_b));

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Baseline: Naive
  dim3 block(16, 16);
  dim3 grid((n + block.x - 1) / block.x, (m + block.y - 1) / block.y);

  // Warmup
  LAUNCH_KERNEL(naive_gemm, grid, block, 0, d_a, d_b, d_c, m, n, k);

  cudaEventRecord(start);
  for (int i = 0; i < 5; ++i)
    LAUNCH_KERNEL(naive_gemm, grid, block, 0, d_a, d_b, d_c, m, n, k);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float naive_ms = 0;
  cudaEventElapsedTime(&naive_ms, start, stop);

  // Optimized: WMMA
  // 1 warp handles 16x16 output.
  // Block size = 128 (4 warps)
  // Grid needed to cover M, N
  int warps_per_block = 4;
  dim3 wmma_block(32 * warps_per_block);
  // width in tiles = n / 16
  // height in tiles = m / 16
  // Each block handles 'warps_per_block' tiles in Y direction or X direction.
  // Let's say each block does 4 tiles in Y.
  dim3 wmma_grid((n / 16), (m / 16 + warps_per_block - 1) / warps_per_block);

  // Warmup
  LAUNCH_KERNEL(wmma_example, wmma_grid, wmma_block, 0, d_a, d_b, d_c, m, n, k);

  cudaEventRecord(start);
  for (int i = 0; i < 5; ++i)
    LAUNCH_KERNEL(wmma_example, wmma_grid, wmma_block, 0, d_a, d_b, d_c, m, n,
                  k);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float wmma_ms = 0;
  cudaEventElapsedTime(&wmma_ms, start, stop);

  std::cout
      << "Throughput (GEMM 1024x1024) Benchmark Results (Average of 5 runs):\n";
  std::cout << "Baseline (Naive CUDA): " << naive_ms / 5.0f << " ms\n";
  std::cout << "Optimized (Tensor Core WMMA): " << wmma_ms / 5.0f << " ms\n";
  std::cout << "Speedup: " << naive_ms / wmma_ms << "x\n\n";

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}
