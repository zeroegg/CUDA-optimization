#include "kernels.h"
#include <iostream>
#include <string>
#include <vector>

void print_help() {
  std::cout << "Usage: cuda_opt [benchmark_name]\n";
  std::cout << "Available benchmarks:\n";
  std::cout << "  latency    - Run Latency Hiding (cp.async) benchmark\n";
  std::cout << "  throughput - Run Throughput (wgmma) benchmark\n";
  std::cout << "  locality   - Run Data Locality benchmark\n";
  std::cout << "  all        - Run all benchmarks\n";
}

int main(int argc, char **argv) {
  if (argc < 2) {
    print_help();
    return 0;
  }

  std::string benchmark = argv[1];

  if (benchmark == "latency" || benchmark == "all") {
    std::cout << "Running Latency Hiding Benchmark...\n";
    launch_latency_hiding_benchmark();
  }

  if (benchmark == "throughput" || benchmark == "all") {
    std::cout << "Running Throughput Benchmark...\n";
    launch_throughput_benchmark();
  }

  if (benchmark == "locality" || benchmark == "all") {
    std::cout << "Running Data Locality Benchmark...\n";
    launch_data_locality_benchmark();
  }

  return 0;
}
