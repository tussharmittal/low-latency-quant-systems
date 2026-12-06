// code_experiments/02_memory/zerocopy_engine.cpp
#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" {
    int64_t* alloc_price_buffer(std::size_t count, int64_t init_price) {
        auto* buf = static_cast<int64_t*>(
            std::malloc(count * sizeof(int64_t))
        );
        if (!buf) {
            return nullptr;
        }
        for (std::size_t i = 0; i < count; ++i) {
            buf[i] = init_price;
        }
        return buf;
    }

    void free_price_buffer(int64_t* buf) {
        std::free(buf);
    }

    void apply_tick_offset(
        int64_t* __restrict__ buf,
        std::size_t count,
        int64_t delta
    ) {
        for (std::size_t i = 0; i < count; ++i) {
            buf[i] += delta;
        }
    }
}