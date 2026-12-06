# code_experiments/02_memory/bench_zerocopy.py
import ctypes
import math
import platform
import subprocess
import sysconfig
import time
import numpy as np

SIZE = 50_000_000
REPEATS = 100
INIT_PRICE = 1_002_500  # $100.2500 scaled by 1e4
PYBUF_WRITE = 0x200


def build_lib() -> ctypes.CDLL:
    so_path = "./zerocopy_engine.so"
    inc = sysconfig.get_path("include")
    cmd = [
        "g++", "-O3", "-march=native", "-shared", "-fPIC", f"-I{inc}"
    ]
    if platform.system() == "Darwin":
        cmd.extend(["-undefined", "dynamic_lookup"])
    cmd.extend(["-o", so_path, "zerocopy_engine.cpp"])
    subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(so_path)
    lib.alloc_price_buffer.argtypes = [ctypes.c_size_t, ctypes.c_int64]
    lib.alloc_price_buffer.restype = ctypes.c_void_p
    lib.free_price_buffer.argtypes = [ctypes.c_void_p]
    lib.apply_tick_offset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
    ]
    return lib


def setup_memoryview_api() -> None:
    ctypes.pythonapi.PyMemoryView_FromMemory.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ssize_t,
        ctypes.c_int,
    ]
    ctypes.pythonapi.PyMemoryView_FromMemory.restype = ctypes.py_object


def percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return s[idx]

    return {"min": s[0], "p50": pct(0.50), "p99": pct(0.99), "max": s[-1]}


def run_zerocopy_benchmark() -> None:
    lib = build_lib()
    setup_memoryview_api()

    c_buf = lib.alloc_price_buffer(SIZE, INIT_PRICE)
    assert c_buf, "Buffer allocation failed"

    np_view = None
    mv = None
    try:
        nbytes = SIZE * ctypes.sizeof(ctypes.c_int64)
        t0 = time.perf_counter()
        mv = ctypes.pythonapi.PyMemoryView_FromMemory(
            c_buf, nbytes, PYBUF_WRITE
        )
        np_view = np.frombuffer(mv, dtype=np.int64)
        view_t = time.perf_counter() - t0

        assert np.shares_memory(mv, np_view)

        # Demonstrate shared read/write visibility across Python and C++
        np_view[0] = INIT_PRICE + 250
        lib.apply_tick_offset(c_buf, SIZE, 50)
        assert np_view[0] == INIT_PRICE + 300

        times: list[float] = []
        for i in range(REPEATS):
            delta = 100 if (i % 2 == 0) else -100
            t0 = time.perf_counter()
            lib.apply_tick_offset(c_buf, SIZE, delta)
            times.append(time.perf_counter() - t0)

        st = percentiles(times)
        print(f"Zero-copy view setup (50M int64) : {view_t * 1e6:.2f} us")
        print(
            f"Shared backing verified          : "
            f"val={np_view[0]} | bytes={mv.nbytes:,}"
        )
        print(
            f"C++ in-place offset (100 runs)   : "
            f"min {st['min']:.4f} s | p50 {st['p50']:.4f} s | "
            f"p99 {st['p99']:.4f} s | max {st['max']:.4f} s"
        )
    finally:
        # Release NumPy and memoryview BEFORE freeing C++ memory
        if np_view is not None:
            del np_view
        if mv is not None:
            del mv
        lib.free_price_buffer(c_buf)


if __name__ == "__main__":
    run_zerocopy_benchmark()