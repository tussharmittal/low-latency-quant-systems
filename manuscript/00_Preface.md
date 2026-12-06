# Preface: Note on the Benchmark Testbed

Systems engineering is an empirical discipline. Every latency figure, memory footprint, bandwidth calculation, and hardware counter printed in this book comes from live execution rather than theoretical estimates.

All local benchmarks in this manuscript—unless explicitly contrasted with a Linux reference run or hardware behavior—were executed on a single standardized workstation (**our testbed**):

| Specification | Local Testbed Configuration |
| :--- | :--- |
| **Processor** | Apple Silicon M5 Pro (ARM64, 18 CPU cores—asymmetric Performance (P) and Efficiency (E) cores—and 20 GPU cores) |
| **Memory Architecture** | 24 GB Unified LPDDR Memory (128-byte CPU cache lines) |
| **Operating System** | macOS (`arm64-apple-darwin27.2.0`, UNIX/Darwin kernel) |
| **Local Compiler** | Apple Clang `21.0.0` (`clang-2100.4.1.1`, aliased to `g++`) |
| **Python & Array Runtime** | Python `3.14.10` (arm64), NumPy `2.5.5` |
| **Production Reference** | x86_64 Linux (64-byte cache lines, GNU GCC, `perf`) |

Two architectural contrasts between our testbed and bare-metal x86_64 Linux trading servers matter throughout this book. First, on core scheduling: Apple Silicon combines Performance (P) and Efficiency (E) cores, and macOS/Darwin does not expose Linux-style hard CPU affinity (`sched_setaffinity`, `taskset`, `isolcpus`) to user space, relying instead on Quality-of-Service classes (`pthread_set_qos_class_self_np`). Second, on memory bandwidth: our testbed's unified LPDDR memory delivers roughly **130–132 GB/s** of single-core streaming read+write bandwidth on contiguous buffers, whereas single-core throughput on x86_64 Linux servers is typically capped around **25–50 GB/s** by Line Fill Buffers (LFBs) and DDR channel topology—meaning Linux readers often hit the memory-bandwidth wall earlier (around `-O1` or `-O2`) rather than seeing a large jump at `-O3`. Your absolute timings will vary by machine, but the scaling laws, memory ratios, and operating system bottlenecks remain universal.