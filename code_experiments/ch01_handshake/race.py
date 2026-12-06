import time
import ctypes

SIZE = 50_000_000 # 50 Million numbers

print(f"Creating data... (This might take a second)")
data = [1.0] * SIZE

# --- TEST 1: PURE PYTHON ---
print("\n--- Running Pure Python ---")
start_py = time.time()

# Add 10 to every number using standard Python
python_result = [x + 10.0 for x in data]

end_py = time.time()
py_time = end_py - start_py
print(f"Python finished in: {py_time:.4f} seconds")


# --- TEST 2: C++ ENGINE ---
print("\n--- Running C++ Engine ---")
engine = ctypes.CDLL('./engine.so')

# Convert Python list to C++ memory
# (We don't time this part, we just want to measure the raw math speed)
c_array = (ctypes.c_float * SIZE)(*data)

start_cpp = time.time()

# Run the math in C++
engine.boost_array(c_array, SIZE)

end_cpp = time.time()
cpp_time = end_cpp - start_cpp
print(f"C++ finished in: {cpp_time:.4f} seconds")

# --- THE VERDICT ---
speedup = py_time / cpp_time
print(f"\n🏆 C++ was {speedup:.1f} times faster!")