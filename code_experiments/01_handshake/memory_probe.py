# memory_probe.py -- runtime-allocated floats vs. compile-time constants
import sys

# (a) Constants: floats live in the code object's co_consts, allocated at
#     compile time, interleaved with other compiler allocations.
const_ticks = [100.1, 100.2, 100.3, 100.4]

# (b) Runtime-allocated: each float is created by arithmetic in a loop.
N = 1_000_000
ticks = [100.0 + i * 0.01 for i in range(N)]

def deltas(objs: list[float]) -> list[int]:
    ids = [id(o) for o in objs]
    return [b - a for a, b in zip(ids, ids[1:])]

print(f"sys.getsizeof(float): {sys.getsizeof(1.5)} bytes (requested size, not allocator block)")
print("constants, address deltas:", deltas(const_ticks))
d = deltas(ticks)
from collections import Counter
c = Counter(d)
print("runtime-allocated, top-5 address deltas over", len(d), "gaps:")
for delta, n in c.most_common(5):
    print(f"  {delta:>10} bytes: {n / len(d):6.2%}")
