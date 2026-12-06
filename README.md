# Low-Latency Quant Systems: Empirical Benchmarks & Memory Probes

Reproducible C++ and Python benchmarks exploring mechanical sympathy, memory layout, compiler optimizations, and language-boundary overhead on 50-million-tick workloads for quantitative finance and systems engineering.

## Repository Structure

* `code_experiments/01_handshake/`
  * `engine.cpp` — C++ kernels (`init_doubles`, `process_doubles_inplace`, `process_doubles_outofplace` with `__restrict__`, `init_floats`, `process_floats_inplace`)
  * `benchmark_ch01.py` — 50M-tick benchmark harness comparing pure Python, NumPy (`float64` and `float32`), and C++ (`-O0` through `-O3 -march=native` and `-O3 -ffast-math`) across 100 alternating repeats (`min`, `p50`, `p99`, `max`), plus the `ctypes` conversion cost
  * `memory_probe.cpp` — C++ address and size probe for contiguous tick arrays
  * `memory_probe.py` — Python address and size probe for `PyFloatObject` heap allocations
* `code_experiments/02_memory/` — Upcoming zero-copy buffer and memory-layout experiments
* `LICENSE` — MIT License

## Benchmark Testbed

All local benchmark numbers below were measured on the following workstation:

| Specification | Local Testbed Configuration |
| :--- | :--- |
| **Processor** | Apple Silicon M5 Pro (ARM64, 18 asymmetric P/E cores, 20 GPU cores) |
| **Memory Architecture** | 24 GB Unified LPDDR Memory (~128–133.5 GB/s streaming read+write; 128-byte cache lines) |
| **Operating System** | macOS (`arm64-apple-darwin27.2.0`) |
| **Compiler** | Apple Clang `21.0.0` (`clang-2100.4.1.1`, aliased to `g++`) |
| **Python & NumPy** | Python `3.14.10` (`arm64`), NumPy `2.5.5` |
| **Production Reference** | x86_64 Linux (64-byte cache lines, GNU GCC, `perf`) |

## Quick Start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy

cd code_experiments/01_handshake

# 1. Inspect contiguous C++ addresses vs. scattered Python heap objects
g++ -O2 -march=native -o memory_probe memory_probe.cpp
./memory_probe
python memory_probe.py

# 2. Run the 50M-tick benchmark (100 repeats per NumPy / C++ kernel)
python benchmark_01.py