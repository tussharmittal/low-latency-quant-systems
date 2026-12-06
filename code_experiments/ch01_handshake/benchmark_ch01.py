# benchmark_ch01.py
import ctypes
import gc
import math
import platform
import subprocess
import sys
import time
from collections.abc import Callable
import numpy as np

SIZE = 50_000_000
REPEATS = 100  # Even & >=100 so alternating steps stay bounded and p99 != max
FACTOR = 1.05
INV_FACTOR = 1.0 / FACTOR


def compile_lib(flag: str, native: bool = True) -> ctypes.CDLL:
    safe = flag.replace("-", "").replace(" ", "_")
    arch_tag = "_native" if native else "_portable"
    lib_path = f"./engine_{safe}{arch_tag}.so"
    cmd = ["g++", *flag.split()]
    if native:
        cmd.append("-march=native")
    cmd.extend(["-shared", "-fPIC", "-o", lib_path, "engine.cpp"])
    subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(lib_path)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    flt_p = ctypes.POINTER(ctypes.c_float)

    lib.init_doubles.argtypes = [dbl_p, ctypes.c_size_t]
    lib.process_doubles_inplace.argtypes = [dbl_p, ctypes.c_size_t, ctypes.c_double]
    lib.process_doubles_outofplace.argtypes = [dbl_p, dbl_p, ctypes.c_size_t, ctypes.c_double]
    lib.init_floats.argtypes = [flt_p, ctypes.c_size_t]
    lib.process_floats_inplace.argtypes = [flt_p, ctypes.c_size_t, ctypes.c_float]
    return lib


def percentiles(times: list[float]) -> dict[str, float]:
    s = sorted(times)
    n = len(s)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return s[idx]

    return {"min": s[0], "p50": pct(0.50), "p99": pct(0.99), "max": s[-1]}


def benchmark_alternating_inplace(
    step_fn: Callable[[float], object], repeats: int = REPEATS
) -> dict[str, float]:
    """Alternates * factor and * (1/factor) to avoid overflow or subnormal drift."""
    times: list[float] = []
    for i in range(repeats):
        mult = FACTOR if (i % 2 == 0) else INV_FACTOR
        t0 = time.perf_counter()
        step_fn(mult)
        times.append(time.perf_counter() - t0)
    return percentiles(times)


def fmt_stats(stats: dict[str, float]) -> str:
    return (
        f"min {stats['min']:.4f} s | p50 {stats['p50']:.4f} s | "
        f"p99 {stats['p99']:.4f} s | max {stats['max']:.4f} s"
    )


def run_benchmark() -> None:
    compiler_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    print("=== BENCHMARK ENVIRONMENT ===")
    print(f"Python   : {sys.version.split()[0]} ({platform.machine()})")
    print(f"NumPy    : {np.__version__}")
    print(f"Compiler : {compiler_ver}")
    print(f"Ticks    : {SIZE:,} | Repeats: {REPEATS}")
    print(f"GIL mode : {getattr(sys, '_is_gil_enabled', lambda: True)()}\n")

    # --- 1. PURE PYTHON (64-bit float) ---
    print("=== 1. PURE PYTHON (64-bit float) ===")
    py_ticks = [100.0] * SIZE

    t0 = time.perf_counter()
    py_out = [p * FACTOR for p in py_ticks]
    py_out_t = time.perf_counter() - t0
    print(f"Python list comp (out-of-place) : {py_out_t:.4f} s")
    del py_out
    gc.collect()

    t0 = time.perf_counter()
    for i in range(SIZE):
        py_ticks[i] *= FACTOR
    py_in_t = time.perf_counter() - t0
    print(f"Python for-loop  (in-place)     : {py_in_t:.4f} s")

    t0 = time.perf_counter()
    c_bridge = (ctypes.c_double * SIZE)(*py_ticks)
    bridge_t = time.perf_counter() - t0
    print(f"ctypes list->c_double copy tax  : {bridge_t:.4f} s\n")

    del py_ticks, c_bridge
    gc.collect()

    # --- 2. NUMPY (Pre-faulted Contiguous C Arrays) ---
    print("=== 2. NUMPY (Pre-faulted Contiguous C Arrays) ===")
    np_d_in = np.full(SIZE, 100.0, dtype=np.float64)
    np_d_out = np.zeros(SIZE, dtype=np.float64)

    out_alloc_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        tmp = np_d_in * FACTOR
        out_alloc_times.append(time.perf_counter() - t0)
        del tmp
    print(f"NumPy float64 (alloc out-of-place) : {fmt_stats(percentiles(out_alloc_times))}")

    prealloc_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        np.multiply(np_d_in, FACTOR, out=np_d_out)
        prealloc_times.append(time.perf_counter() - t0)
    print(f"NumPy float64 (prealloc out)       : {fmt_stats(percentiles(prealloc_times))}")

    np_d_stats = benchmark_alternating_inplace(
        lambda m, arr=np_d_in: arr.__imul__(m)
    )
    print(f"NumPy float64 (in-place)           : {fmt_stats(np_d_stats)}")

    del np_d_in, np_d_out
    gc.collect()

    np_f_in = np.full(SIZE, 100.0, dtype=np.float32)
    np_f_stats = benchmark_alternating_inplace(
        lambda m, arr=np_f_in: arr.__imul__(np.float32(m))
    )
    print(f"NumPy float32 (in-place)           : {fmt_stats(np_f_stats)}\n")

    del np_f_in
    gc.collect()

    # --- 3. C++ ENGINE (-march=native, 64-bit double) ---
    print("=== 3. C++ ENGINE (-march=native) ===")
    c_d_in = (ctypes.c_double * SIZE)()
    c_d_out = (ctypes.c_double * SIZE)()

    lib_o0 = compile_lib("-O0", native=True)
    lib_o3 = compile_lib("-O3", native=True)

    lib_o3.init_doubles(c_d_in, SIZE)
    lib_o3.init_doubles(c_d_out, SIZE)

    o0_out_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        lib_o0.process_doubles_outofplace(c_d_in, c_d_out, SIZE, FACTOR)
        o0_out_times.append(time.perf_counter() - t0)
    print(f"C++ -O0 double (out-of-place)      : {fmt_stats(percentiles(o0_out_times))}")

    o0_in_stats = benchmark_alternating_inplace(
        lambda m: lib_o0.process_doubles_inplace(c_d_in, SIZE, m)
    )
    print(f"C++ -O0 double (in-place)          : {fmt_stats(o0_in_stats)}")

    o3_out_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        lib_o3.process_doubles_outofplace(c_d_in, c_d_out, SIZE, FACTOR)
        o3_out_times.append(time.perf_counter() - t0)
    print(f"C++ -O3 double (out-of-place)      : {fmt_stats(percentiles(o3_out_times))}")

    o3_in_stats = benchmark_alternating_inplace(
        lambda m: lib_o3.process_doubles_inplace(c_d_in, SIZE, m)
    )
    bw_d_min = (SIZE * 8 * 2) / o3_in_stats["min"] / 1e9
    bw_d_p50 = (SIZE * 8 * 2) / o3_in_stats["p50"] / 1e9
    print(
        f"C++ -O3 double (in-place)          : {fmt_stats(o3_in_stats)} "
        f"(BW min ~{bw_d_min:.1f} GB/s, p50 ~{bw_d_p50:.1f} GB/s)"
    )

    # --- 4. COMPILER FLAG SWEEP (64-bit double, in-place, -march=native) ---
    print("\n=== 4. COMPILER FLAG SWEEP (64-bit double, in-place, -march=native) ===")
    for flag in ["-O0", "-O1", "-O2", "-O3", "-Os", "-O3 -ffast-math"]:
        lib = compile_lib(flag, native=True)
        lib.init_doubles(c_d_in, SIZE)
        stats = benchmark_alternating_inplace(
            lambda m, fn=lib.process_doubles_inplace: fn(c_d_in, SIZE, m)
        )
        print(f"Flag {flag:<15} | {fmt_stats(stats)}")

    del c_d_in, c_d_out
    gc.collect()

    c_f_in = (ctypes.c_float * SIZE)()
    lib_o3.init_floats(c_f_in, SIZE)
    f_stats = benchmark_alternating_inplace(
        lambda m: lib_o3.process_floats_inplace(c_f_in, SIZE, float(m))
    )
    bw_f_min = (SIZE * 4 * 2) / f_stats["min"] / 1e9
    bw_f_p50 = (SIZE * 4 * 2) / f_stats["p50"] / 1e9
    print(
        f"\nC++ -O3 float32 (in-place)         : {fmt_stats(f_stats)} "
        f"(BW min ~{bw_f_min:.1f} GB/s, p50 ~{bw_f_p50:.1f} GB/s)"
    )


if __name__ == "__main__":
    run_benchmark()