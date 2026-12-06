// code_experiments/02_memory/wire_to_host.hpp
#pragma once
#include <cstdint>
#include <cstring>

enum TickFlags : uint8_t {
    FLAG_NONE         = 0U,
    FLAG_AGGRESSIVE   = 1U << 0,
    FLAG_SNAPSHOT     = 1U << 1,
    FLAG_END_OF_BATCH = 1U << 2,
};

struct PackedTick {
    uint64_t ts_ns;        // 8B (offset 0)
    uint64_t order_id;     // 8B (offset 8)
    int64_t  price_scaled; // 8B (offset 16)
    uint32_t qty;          // 4B (offset 24)
    uint16_t symbol_idx;   // 2B (offset 28)
    uint8_t  side;         // 1B (offset 30): 'B' or 'S'
    uint8_t  flags;        // 1B (offset 31): TickFlags bitmask -> 32B total
};

inline uint16_t load_u16_be(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return __builtin_bswap16(v);
}

inline uint32_t load_u32_be(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return __builtin_bswap32(v);
}

inline uint64_t load_u64_be(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return __builtin_bswap64(v);
}

inline PackedTick parse_wire_tick(const uint8_t* w) {
    PackedTick out{};
    out.ts_ns = load_u64_be(w + 0);
    out.order_id = load_u64_be(w + 8);
    out.price_scaled = static_cast<int64_t>(load_u64_be(w + 16));
    out.qty = load_u32_be(w + 24);
    out.symbol_idx = load_u16_be(w + 28);
    out.side = w[30];
    out.flags = w[31];
    return out;
}