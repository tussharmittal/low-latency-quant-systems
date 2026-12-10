// latency_probe.cpp -- per-event service-time distribution (closed loop)
// Build: g++ -std=c++20 -O3 -march=native latency_probe.cpp -o latency_probe
// Run:   taskset -c 3 ./latency_probe 5000000 1000   (events, feed period in ns)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(__x86_64__)
  #include <x86intrin.h>
#endif

static inline uint64_t ticks() {
#if defined(__x86_64__)
    _mm_lfence();                       // keep earlier work from leaking past the read
    uint64_t t = __rdtsc();             // constant-rate (invariant) TSC, not a cycle counter
    _mm_lfence();
    return t;
#elif defined(__aarch64__)
    uint64_t t;
    asm volatile("isb; mrs %0, cntvct_el0" : "=r"(t));  // fixed-frequency system counter
    return t;
#else
    return std::chrono::steady_clock::now().time_since_epoch().count();
#endif
}

static double ns_per_tick() {
#if defined(__aarch64__)
    uint64_t f; asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return 1e9 / double(f);
#elif defined(__x86_64__)
    using clk = std::chrono::steady_clock;
    auto c0 = clk::now(); uint64_t t0 = ticks();
    while (clk::now() - c0 < std::chrono::milliseconds(200)) {}
    uint64_t t1 = ticks(); auto c1 = clk::now();
    return double(std::chrono::duration_cast<std::chrono::nanoseconds>(c1 - c0).count()) / double(t1 - t0);
#else
    return 1.0;
#endif
}

constexpr int NSYM = 64;
struct Book {                           // SoA: one EWMA lane per instrument
    alignas(64) double ema[NSYM];
    alignas(64) double last[NSYM];
};

int main(int argc, char** argv) {
    const size_t N = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 5'000'000;
    const double alpha = 0.1;
    const double k = ns_per_tick();
    const uint64_t period = uint64_t((argc > 2 ? std::strtod(argv[2], nullptr) : 1000.0) / k);
    Book book{};
    for (int i = 0; i < NSYM; i++) book.ema[i] = book.last[i] = 100.0;

    // Pre-generate events and pre-fault every buffer BEFORE timing.
    std::vector<uint8_t> sym(N);
    std::vector<double>  px(N);
    std::vector<uint64_t> lat(N), olat(N);   // service time / open-loop (vs. intended arrival)
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < N; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;              // xorshift64
        sym[i] = uint8_t(s % NSYM);
        px[i]  = 100.0 + double(s >> 40) * 1e-7;
        lat[i] = 0;
    }

    // Timer floor: back-to-back reads.
    std::vector<uint64_t> floor_(100000);
    for (auto& f : floor_) { uint64_t a = ticks(); uint64_t b = ticks(); f = b - a; }
    std::sort(floor_.begin(), floor_.end());

    double sink = 0.0;
    const uint64_t start = ticks() + 1000000;
    for (size_t i = 0; i < N; i++) {
        const uint64_t intended = start + i * period;
        while (ticks() < intended) {}            // fixed-rate feed; late events stay late
        uint64_t t0 = ticks();
        const int k = sym[i];
        const double x = px[i];
        book.ema[k] = alpha * x + (1.0 - alpha) * book.ema[k];     // the "strategy"
        double sig = book.ema[k] - book.last[k];
        book.last[k] = x;
        sink += (sig > 0.001) ? sig : 0.0;                          // data-dependent branch
        uint64_t t1 = ticks();
        lat[i] = t1 - t0;
        olat[i] = t1 - intended;
    }

    std::sort(lat.begin(), lat.end());
    std::sort(olat.begin(), olat.end());
    std::printf("events=%zu  period=%.0f ns  timer_floor_p50=%.1f ns  (tick=%.3f ns)  sink=%g\n",
                N, double(period) * k, floor_[floor_.size() / 2] * k, k, sink);
    std::printf("%-9s %14s %16s\n", "", "service (ns)", "open-loop (ns)");
    auto at = [&](const std::vector<uint64_t>& v, double p) {
        return v[std::min(N - 1, size_t(p * double(N)))] * k; };
    for (double p : {0.50, 0.90, 0.99, 0.999, 0.9999})
        std::printf("p%-8g %14.1f %16.1f\n", p * 100, at(lat, p), at(olat, p));
    std::printf("%-9s %14.1f %16.1f\n", "max", lat.back() * k, olat.back() * k);
    return 0;
}
