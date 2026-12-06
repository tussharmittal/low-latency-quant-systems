// code_experiments/02_memory/parse_wire_bench.cpp
// Compile: g++ -std=c++20 -O3 -march=native -shared -fPIC -o parse_wire_bench.so parse_wire_bench.cpp
#include "wire_to_host.hpp"
#include <cstddef>
#include <cstdint>

extern "C" {
    void fill_be_wire_ticks(
        uint8_t* wire_buf,
        std::size_t n,
        int64_t base_price_scaled,
        uint32_t base_qty
    ) {
        const uint16_t sym_be = __builtin_bswap16(1U);

        for (std::size_t i = 0; i < n; ++i) {
            uint8_t* dst = wire_buf + i * 32U;

            // Vary price and qty across ticks to exercise all byte lanes
            const int64_t px =
                base_price_scaled + static_cast<int64_t>((i % 1024U) * 5U);
            const uint32_t q =
                base_qty + static_cast<uint32_t>(i % 250U);

            const uint64_t ts_be = __builtin_bswap64(
                static_cast<uint64_t>(i)
            );
            const uint64_t ord_be = __builtin_bswap64(
                static_cast<uint64_t>(i + 1U)
            );
            const uint64_t px_be = __builtin_bswap64(
                static_cast<uint64_t>(px)
            );
            const uint32_t qty_be = __builtin_bswap32(q);

            std::memcpy(dst + 0, &ts_be, sizeof(ts_be));
            std::memcpy(dst + 8, &ord_be, sizeof(ord_be));
            std::memcpy(dst + 16, &px_be, sizeof(px_be));
            std::memcpy(dst + 24, &qty_be, sizeof(qty_be));
            std::memcpy(dst + 28, &sym_be, sizeof(sym_be));
            dst[30] = static_cast<uint8_t>((i % 2U == 0U) ? 'B' : 'S');
            dst[31] = static_cast<uint8_t>(FLAG_AGGRESSIVE);
        }
    }

    int64_t parse_and_notional(const uint8_t* wire_buf, std::size_t n) {
        int64_t total = 0;
        for (std::size_t i = 0; i < n; ++i) {
            PackedTick t = parse_wire_tick(wire_buf + i * 32U);
            total += t.price_scaled * static_cast<int64_t>(t.qty);
        }
        return total;
    }
}