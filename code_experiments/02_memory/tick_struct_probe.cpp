// code_experiments/02_memory/tick_struct_probe.cpp
//Compile: g++ -std=c++20 -O2 tick_struct_probe.cpp -o tick_struct_probe && ./tick_struct_probe

#include "wire_to_host.hpp"
#include <cstddef>
#include <cstdint>
#include <iostream>

struct PaddedTick {
    uint8_t  msg_type;     // 1B (+7B padding before 8B uint64_t)
    uint64_t ts_ns;        // 8B
    uint8_t  side;         // 1B (+7B padding before 8B uint64_t)
    uint64_t order_id;     // 8B
    int64_t  price_scaled; // 8B
    uint32_t qty;          // 4B (+4B trailing padding to 8B multiple)
};

int main() {
    std::cout << "sizeof(PaddedTick) = " << sizeof(PaddedTick)
              << " B (price offset = "
              << offsetof(PaddedTick, price_scaled) << ")\n";
    std::cout << "sizeof(PackedTick) = " << sizeof(PackedTick)
              << " B (price offset = "
              << offsetof(PackedTick, price_scaled) << ")\n";
    return 0;
}
