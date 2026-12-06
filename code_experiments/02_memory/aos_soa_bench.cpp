// code_experiments/02_memory/aos_soa_bench.cpp
// Compile: g++ -std=c++20 -O3 -march=native -shared -fPIC -o aos_soa_bench.so aos_soa_bench.cpp
#include <cstddef>
#include <cstdint>

struct alignas(32) TickAoS {
    uint64_t ts_ns;
    uint64_t order_id;
    int64_t  price_scaled;
    uint32_t qty;
    uint16_t symbol_idx;
    uint8_t  side;
    uint8_t  flags;
};

struct TickSoA {
    const int64_t*  price_scaled;
    const uint32_t* qty;
    const uint64_t* ts_ns;
};

extern "C" {
    void fill_aos_ticks(
        TickAoS* __restrict__ t,
        std::size_t n,
        int64_t base_price_scaled,
        uint32_t base_qty
    ) {
        for (std::size_t i = 0; i < n; ++i) {
            t[i].ts_ns = static_cast<uint64_t>(i);
            t[i].order_id = static_cast<uint64_t>(i + 1U);
            t[i].price_scaled =
                base_price_scaled + static_cast<int64_t>((i % 1024U) * 5U);
            t[i].qty = base_qty + static_cast<uint32_t>(i % 250U);
            t[i].symbol_idx = 1U;
            t[i].side = static_cast<uint8_t>((i % 2U == 0U) ? 'B' : 'S');
            t[i].flags = 1U;
        }
    }

    int64_t notional_aos(const TickAoS* __restrict__ t, std::size_t n) {
        int64_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += t[i].price_scaled * static_cast<int64_t>(t[i].qty);
        }
        return acc;
    }

    int64_t notional_soa(TickSoA s, std::size_t n) {
        int64_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += s.price_scaled[i] * static_cast<int64_t>(s.qty[i]);
        }
        return acc;
    }

    int64_t sum_px_aos(const TickAoS* __restrict__ t, std::size_t n) {
        int64_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += t[i].price_scaled;
        }
        return acc;
    }

    int64_t sum_px_soa(const int64_t* __restrict__ px, std::size_t n) {
        int64_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += px[i];
        }
        return acc;
    }
}