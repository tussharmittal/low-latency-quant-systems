# memory_probe.py
import sys

ticks = [100.1, 100.2, 100.3, 100.4]
print(f"Size of one Python float object: {sys.getsizeof(ticks[0])} bytes")
for i, price in enumerate(ticks):
    print(f"tick[{i}] = {price} | memory address = {hex(id(price))}")

# python3 memory_probe.py