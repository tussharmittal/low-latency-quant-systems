// code_experiments/02_memory/lob_level_preview.hpp
#include <cstddef>
#include <cstdint>

struct alignas(32) PriceLevel {
    int64_t  price_scaled; // 8B: scaled tick price
    uint64_t total_qty;    // 8B: aggregate resting size at this level
    uint32_t order_count;  // 4B: active orders at this level
    uint32_t reserved;     // 4B: explicit padding to 24B
    uint64_t pad_align;    // 8B: reaches exact 32B aligned slot
};

static_assert(sizeof(PriceLevel) == 32, "PriceLevel must be 32 bytes");