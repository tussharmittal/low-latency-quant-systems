// engine.cpp
#include <cstddef>

extern "C" {

void noop(void) {}   // for measuring the FFI call floor

void init_doubles(double* arr, std::size_t size) {
    for (std::size_t i = 0; i < size; i++) arr[i] = 100.0;
}

void process_doubles_inplace(double* arr, std::size_t size, double factor) {
    for (std::size_t i = 0; i < size; i++) arr[i] = arr[i] * factor;
}

void process_doubles_outofplace(const double* __restrict__ in,
                                double* __restrict__ out,
                                std::size_t size, double factor) {
    for (std::size_t i = 0; i < size; i++) out[i] = in[i] * factor;
}

// Identical to the above but WITHOUT restrict: lets you test what
// __restrict__ actually buys on your compiler/target.
void process_doubles_outofplace_norestrict(const double* in, double* out,
                                           std::size_t size, double factor) {
    for (std::size_t i = 0; i < size; i++) out[i] = in[i] * factor;
}

void init_floats(float* arr, std::size_t size) {
    for (std::size_t i = 0; i < size; i++) arr[i] = 100.0f;
}

void process_floats_inplace(float* arr, std::size_t size, float factor) {
    for (std::size_t i = 0; i < size; i++) arr[i] = arr[i] * factor;
}

}
