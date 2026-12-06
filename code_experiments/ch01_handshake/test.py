# test.py
import ctypes

# 1. Load the C++ engine we just built
engine = ctypes.CDLL('./engine.so')

# 2. Our starting data
data = [1.0, 2.0, 3.0, 4.0]
print(f"Python starting data: {data}")

# 3. Convert to a C++ memory array
c_array = (ctypes.c_float * len(data))(*data)

# 4. Run the C++ math
engine.boost_array(c_array, len(data))

# 5. Bring it back to Python
result = [c_array[i] for i in range(len(data))]
print(f"Result after C++ engine: {result}")