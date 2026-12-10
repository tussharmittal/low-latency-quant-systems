# benchmark_01.py -- throughput / memory-layout calibration experiment
import argparse, ctypes, math, platform, resource, subprocess, time
from collections.abc import Callable
import numpy as np
from numpy.typing import NDArray

SIZE = 50_000_000
REPEATS = 100            # native / NumPy kernels
REPEATS_PY = 5           # pure-Python kernels (each pass is ~0.5-1 s)
FACTOR = 1.05
INV_FACTOR = 1.0 / FACTOR


def compile_lib(flags: list[str], native: bool, tag: str) -> ctypes.CDLL:
    path = f"./engine_{tag}.so"
    cmd = ["g++", "-std=c++20", *flags]
    if native:
        cmd.append("-march=native")      # see §1.4 caveats
    cmd += ["-shared", "-fPIC", "-o", path, "engine.cpp"]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(path)
    d, f, n = (ctypes.POINTER(ctypes.c_double),
               ctypes.POINTER(ctypes.c_float), ctypes.c_size_t)
    lib.noop.argtypes = []
    lib.init_doubles.argtypes = [d, n]
    lib.process_doubles_inplace.argtypes = [d, n, ctypes.c_double]
    lib.process_doubles_outofplace.argtypes = [d, d, n, ctypes.c_double]
    lib.process_doubles_outofplace_norestrict.argtypes = [d, d, n, ctypes.c_double]
    lib.init_floats.argtypes = [f, n]
    lib.process_floats_inplace.argtypes = [f, n, ctypes.c_float]
    return lib


def stats(samples: list[float]) -> dict[str, int | float]:
    s = sorted(samples)
    n = len(s)
    def nearest_rank(p: float) -> float:  # p99 of n=100 is the 2nd-largest sample
        return s[min(n - 1, max(0, math.ceil(p * n) - 1))]
    return {"n": n, "min": s[0], "p50": nearest_rank(0.50),
            "p99": nearest_rank(0.99), "max": s[-1]}


def timed(step: Callable[[int], object], repeats: int) -> dict[str, int | float]:
    """Time step(i); also return per-run deltas of selected rusage counters."""
    times: list[float] = []
    faults: list[int] = []
    nivcsw: list[int] = []
    for i in range(repeats):
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter_ns()
        step(i)
        t1 = time.perf_counter_ns()
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        times.append((t1 - t0) / 1e6)                 # milliseconds
        faults.append(r1.ru_minflt - r0.ru_minflt)
        nivcsw.append(r1.ru_nivcsw - r0.ru_nivcsw)
    out = stats(times)
    out["minflt_total"] = sum(faults)
    out["nivcsw_total"] = sum(nivcsw)
    return out


def mult(i: int) -> float: return FACTOR if i % 2 == 0 else INV_FACTOR


def row(name: str, r: dict[str, int | float]) -> None:
    print(f"{name:<44} n={r['n']:<4} min={r['min']:9.3f} p50={r['p50']:9.3f} "
          f"p99={r['p99']:9.3f} max={r['max']:9.3f} ms | "
          f"minflt={r['minflt_total']:<8} nivcsw={r['nivcsw_total']}")


def checksum(a: NDArray[np.float64]) -> tuple[float, float, float]:  # touch a few elements so nothing is dead code; verify values
    return float(a[0]), float(a[len(a) // 2]), float(a[-1])


def main(size: int, sweep: bool):
    print(f"# python {platform.python_version()}  numpy {np.__version__}  "
          f"machine {platform.machine()}  pagesize {resource.getpagesize()}  size={size}")

    # --- FFI call floor ---------------------------------------------------
    lib = compile_lib(["-O3"], True, "O3_native")
    for _ in range(1000): lib.noop()
    t0 = time.perf_counter_ns()
    for _ in range(100_000): lib.noop()
    print(f"ctypes noop call: {(time.perf_counter_ns() - t0) / 100_000:.0f} ns/call "
          f"(includes Python loop overhead)")

    # --- Pure Python ------------------------------------------------------
    py = [100.0] * size
    def py_inplace(i: int) -> None:
        m = mult(i)
        for k in range(size):
            py[k] *= m
    row("Python for-loop in-place", timed(py_inplace, REPEATS_PY))
    def py_listcomp(i: int) -> None:
        nonlocal py
        m = mult(i)
        py = [x * m for x in py]
    row("Python list-comp out-of-place", timed(py_listcomp, REPEATS_PY))
    del py

    # --- NumPy ------------------------------------------------------------
    a = np.full(size, 100.0)
    row("NumPy f64 in-place (*=)", timed(lambda i: np.multiply(a, mult(i), out=a), REPEATS))
    print("  checksum:", checksum(a))
    b = np.empty_like(a)
    row("NumPy f64 prealloc out=", timed(lambda i: np.multiply(a, mult(i), out=b), REPEATS))
    row("NumPy f64 alloc out-of-place", timed(lambda i: np.multiply(a, mult(i)), REPEATS))

    # --- C++ via ctypes on NumPy buffers (zero-copy) ----------------------
    dp = ctypes.POINTER(ctypes.c_double)
    cfgs = [("-O0", ["-O0"], True), ("-O3", ["-O3"], True)] if not sweep else [
        ("-O0", ["-O0"], True), ("-O1", ["-O1"], True), ("-Os", ["-Os"], True),
        ("-O2", ["-O2"], True), ("-O3", ["-O3"], True),
        ("-O3 -ffast-math", ["-O3", "-ffast-math"], True),
        ("-O3 (portable)", ["-O3"], False)]
    for name, flags, native in cfgs:
        tag = name.replace(" ", "_").replace("-", "").replace("(", "").replace(")", "")
        L = compile_lib(flags, native, tag)
        a = np.empty(size); L.init_doubles(a.ctypes.data_as(dp), size)
        b = np.empty(size); L.init_doubles(b.ctypes.data_as(dp), size)
        pa, pb = a.ctypes.data_as(dp), b.ctypes.data_as(dp)
        row(f"C++ {name} in-place", timed(lambda i: L.process_doubles_inplace(pa, size, mult(i)), REPEATS))
        row(f"C++ {name} out-of-place (restrict)", timed(lambda i: L.process_doubles_outofplace(pa, pb, size, mult(i)), REPEATS))
        row(f"C++ {name} out-of-place (no restrict)", timed(lambda i: L.process_doubles_outofplace_norestrict(pa, pb, size, mult(i)), REPEATS))
        print("  checksum:", checksum(a))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--no-sweep", action="store_true")
    args = ap.parse_args()
    main(args.size, not args.no_sweep)
