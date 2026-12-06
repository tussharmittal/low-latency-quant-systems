# benchmark_01.py

import argparse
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
SWEEP_FLAGS = ["-O0", "-O1", "-Os", "-O2", "-O3", "-O3 -ffast-math"]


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
    step_fn: Callable[[float], None], repeats: int = REPEATS
) -> dict[str, float]:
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


def run_benchmark(include_sweep: bool = True) -> None:
    compiler_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    print("=== BENCHMARK ENVIRONMENT ===")
    print(f"Python   : {sys.version.split()[0]} ({platform.machine()})")
    print(f"NumPy    : {np.__version__}")
    print(f"Compiler : {compiler_ver}")
    print(f"Ticks    : {SIZE:,} | Repeats: {REPEATS}")
    print(f"GIL mode : {getattr(sys, '_is_gil_enabled', lambda: True)()}\n")

    # 1. Pure Python (64-bit float)
    py_ticks = [100.0] * SIZE
    t0 = time.perf_counter()
    py_out = [p * FACTOR for p in py_ticks]
    py_out_t = time.perf_counter() - t0
    del py_out
    gc.collect()

    t0 = time.perf_counter()
    for i in range(SIZE):
        py_ticks[i] *= FACTOR
    py_in_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    c_bridge = (ctypes.c_double * SIZE)(*py_ticks)
    bridge_t = time.perf_counter() - t0
    del py_ticks, c_bridge
    gc.collect()

    print("=== 1. PURE PYTHON (64-bit float) ===")
    print(f"Python list comp (out-of-place) : {py_out_t:.4f} s")
    print(f"Python for-loop  (in-place)     : {py_in_t:.4f} s")
    print(f"ctypes list->c_double copy tax  : {bridge_t:.4f} s\n")

    # 2. NumPy (Pre-faulted Contiguous C Arrays)
    np_d_in = np.full(SIZE, 100.0, dtype=np.float64)
    np_d_out = np.zeros(SIZE, dtype=np.float64)

    out_alloc_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        tmp = np_d_in * FACTOR
        out_alloc_times.append(time.perf_counter() - t0)
        del tmp

    prealloc_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        np.multiply(np_d_in, FACTOR, out=np_d_out)
        prealloc_times.append(time.perf_counter() - t0)

    def step_np_d(m: float, arr: np.ndarray = np_d_in) -> None:
        arr *= m

    np_d_stats = benchmark_alternating_inplace(step_np_d)
    del np_d_in, np_d_out
    gc.collect()

    np_f_in = np.full(SIZE, 100.0, dtype=np.float32)

    def step_np_f(m: float, arr: np.ndarray = np_f_in) -> None:
        arr *= np.float32(m)

    np_f_stats = benchmark_alternating_inplace(step_np_f)
    del np_f_in
    gc.collect()

    print("=== 2. NUMPY (Pre-faulted Contiguous C Arrays) ===")
    print(f"NumPy float64 (alloc out-of-place) : {fmt_stats(percentiles(out_alloc_times))}")
    print(f"NumPy float64 (prealloc out)       : {fmt_stats(percentiles(prealloc_times))}")
    print(f"NumPy float64 (in-place)           : {fmt_stats(np_d_stats)}")
    print(f"NumPy float32 (in-place)           : {fmt_stats(np_f_stats)}\n")

    # 3. C++ Engine (-march=native, 64-bit double & 32-bit float)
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

    o0_in_stats = benchmark_alternating_inplace(
        lambda m: lib_o0.process_doubles_inplace(c_d_in, SIZE, m)
    )

    o3_out_times: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        lib_o3.process_doubles_outofplace(c_d_in, c_d_out, SIZE, FACTOR)
        o3_out_times.append(time.perf_counter() - t0)

    o3_in_stats = benchmark_alternating_inplace(
        lambda m: lib_o3.process_doubles_inplace(c_d_in, SIZE, m)
    )

    c_f_in = (ctypes.c_float * SIZE)()
    lib_o3.init_floats(c_f_in, SIZE)
    f32_stats = benchmark_alternating_inplace(
        lambda m: lib_o3.process_floats_inplace(c_f_in, SIZE, float(m))
    )

    bw_d_min = (SIZE * 8 * 2) / o3_in_stats["min"] / 1e9
    bw_d_p50 = (SIZE * 8 * 2) / o3_in_stats["p50"] / 1e9
    bw_f_min = (SIZE * 4 * 2) / f32_stats["min"] / 1e9
    bw_f_p50 = (SIZE * 4 * 2) / f32_stats["p50"] / 1e9

    print("=== 3. C++ ENGINE (-march=native) ===")
    print(f"C++ -O0 double (out-of-place)      : {fmt_stats(percentiles(o0_out_times))}")
    print(f"C++ -O0 double (in-place)          : {fmt_stats(o0_in_stats)}")
    print(f"C++ -O3 double (out-of-place)      : {fmt_stats(percentiles(o3_out_times))}")
    print(
        f"C++ -O3 double (in-place)          : {fmt_stats(o3_in_stats)} "
        f"(BW min ~{bw_d_min:.1f} GB/s, p50 ~{bw_d_p50:.1f} GB/s)"
    )
    print(
        f"C++ -O3 float32 (in-place)         : {fmt_stats(f32_stats)} "
        f"(BW min ~{bw_f_min:.1f} GB/s, p50 ~{bw_f_p50:.1f} GB/s)"
    )

    # 4. Full Six-Flag Compiler Sweep (64-bit double, in-place, -march=native)
    if include_sweep:
        print("\n=== 4. COMPILER FLAG SWEEP (64-bit double, in-place, -march=native) ===")
        for flag in SWEEP_FLAGS:
            lib = compile_lib(flag, native=True)
            lib.init_doubles(c_d_in, SIZE)
            stats = benchmark_alternating_inplace(
                lambda m, fn=lib.process_doubles_inplace: fn(c_d_in, SIZE, m)
            )
            print(f"Flag {flag:<15} | {fmt_stats(stats)}")

    del c_d_in, c_d_out, c_f_in
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chapter 1 50M-tick benchmark")
    parser.add_argument(
        "--no-sweep",
        action="store_true",
        help="Skip the six-flag compiler sweep for faster runs",
    )
    args = parser.parse_args()
    run_benchmark(include_sweep=not args.no_sweep)