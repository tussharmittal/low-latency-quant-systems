// memory_probe.cpp
#include <iostream>

int main() {
    float ticks[4] = {100.1f, 100.2f, 100.3f, 100.4f};
    std::cout << "Size of one C++ float: " << sizeof(ticks[0]) << " bytes\n";
    for (int i = 0; i < 4; i++) {
        std::cout << "ticks[" << i << "] = " << ticks[i]
                  << " | memory address = " << &ticks[i] << "\n";
    }
    return 0;
}

//g++ -o memory_probe memory_probe.cpp && ./memory_probe