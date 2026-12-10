// pointer_chase.cpp -- dependent-load latency vs. working-set size
// Build: g++ -std=c++20 -O2 pointer_chase.cpp -o pointer_chase
// Run:   taskset -c 3 ./pointer_chase [max_MiB=256]
//        (repeat with THP/hugetlbfs to separate TLB effects from cache effects)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const size_t max_bytes = (argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 256) << 20;
    std::mt19937_64 rng(42);
    std::printf("%12s %12s\n", "bytes", "ns/load");
    for (size_t bytes = 4 * 1024; bytes <= max_bytes; bytes *= 2) {
        const size_t n = bytes / sizeof(size_t);
        std::vector<size_t> idx(n), next(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin() + 1, idx.end(), rng);       // random permutation of all slots
        for (size_t i = 0; i < n; i++) next[idx[i]] = idx[(i + 1) % n];   // links them into ONE cycle

        size_t p = 0;
        for (size_t i = 0; i < n; i++) p = next[p];          // warm-up / fault pages
        const size_t steps = std::max<size_t>(n, 10'000'000);
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < steps; i++) p = next[p];      // each load depends on the last
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / double(steps);
        std::printf("%12zu %12.2f   (sink %zu)\n", bytes, ns, p);
    }
}
