# bench_flags.py
import ctypes
import subprocess
import time

SIZE = 50_000_000
FLAGS = ["-O0", "-O1", "-O2", "-O3", "-Os", "-O3 -ffast-math"]

print("Allocating 50M float C buffer (200 MB)...")
c_array = (ctypes.c_float * SIZE)()

for flag in FLAGS:
    safe_name = flag.replace("-", "").replace(" ", "_")
    lib_name = f"./engine_{safe_name}.so"
    subprocess.run(
        ["g++", *flag.split(), "-shared", "-fPIC", "-o", lib_name, "engine.cpp"],
        check=True,
    )
    engine = ctypes.CDLL(lib_name)

    # Populate real prices and fault all RAM pages before timing
    engine.init_ticks(c_array, SIZE)

    times: list[float] = []
    for _ in range(5):
        start = time.perf_counter()
        engine.process_ticks(c_array, SIZE)
        times.append(time.perf_counter() - start)

    best_t = min(times)
    avg_t = sum(times) / len(times)
    print(f"Flag {flag:<15} | Best: {best_t:.4f} s | Avg: {avg_t:.4f} s")
