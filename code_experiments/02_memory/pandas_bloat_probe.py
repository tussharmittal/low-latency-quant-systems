# code_experiments/02_memory/pandas_bloat_probe.py
import time
import numpy as np
import pandas as pd

N = 1_000_000
df = pd.DataFrame({
    "ts_ns": np.arange(N, dtype=np.int64),
    "symbol": ["AAPL"] * N,  # object dtype -> Python string pointers
    "side": ["B"] * N,
    "price_scaled": np.full(N, 1_002_500, dtype=np.int64),
    "qty": np.full(N, 100, dtype=np.uint32),
})

raw_bytes = N * (8 + 8 + 4)   # int64 price + int64 ts + uint32 qty = 20B/row
packed_struct_bytes = N * 32  # 32B PackedTick

px_col = df["price_scaled"].to_numpy(dtype=np.int64)

t0 = time.perf_counter()
total_px = 0
for i in range(10_000):
    val = df.at[i, "price_scaled"]
    total_px += int(np.int64(val))  # type: ignore[arg-type]
df_at_10k_ms = (time.perf_counter() - t0) * 1e3

t0 = time.perf_counter()
arr_sum = int(px_col[:10_000].sum())
np_slice_10k_ms = (time.perf_counter() - t0) * 1e3

print(f"DataFrame deep memory : {df.memory_usage(deep=True).sum():,} bytes")
print(f"Core numeric arrays   : {raw_bytes:,} bytes")
print(f"PackedTick (32B x N)  : {packed_struct_bytes:,} bytes")
print(f"10k df.at lookups     : {df_at_10k_ms:.3f} ms (sum={total_px})")
print(f"10k NumPy slice sum   : {np_slice_10k_ms:.3f} ms (sum={arr_sum})")