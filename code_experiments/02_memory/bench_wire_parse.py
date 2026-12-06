# code_experiments/02_memory/bench_wire_parse.py
import ctypes
import math
import subprocess
import time
import numpy as np

SIZE = 50_000_000
WIRE_BYTES = SIZE * 32
REPEATS = 100
BASE_PRICE = 1_002_500
BASE_QTY = 100


def build_lib() -> ctypes.CDLL:
    so_path = "./parse_wire_bench.so"
    subprocess.run(
        [
            "g++", "-std=c++20", "-O3", "-march=native",
            "-shared", "-fPIC", "-o", so_path, "parse_wire_bench.cpp",
        ],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    lib.fill_be_wire_ticks.argtypes = [
        u8_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_uint32
    ]
    lib.parse_and_notional.argtypes = [u8_p, ctypes.c_size_t]
    lib.parse_and_notional.restype = ctypes.c_int64
    return lib


def expected_notional() -> int:
    idx = np.arange(SIZE, dtype=np.int64)
    px = BASE_PRICE + (idx % 1024) * 5
    qty = BASE_QTY + (idx % 250)
    return int((px * qty).sum())


def percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return s[idx]

    return {"min": s[0], "p50": pct(0.50), "p99": pct(0.99), "max": s[-1]}


def main() -> None:
    lib = build_lib()
    wire_arr = np.zeros(WIRE_BYTES, dtype=np.uint8)
    wire_ptr = wire_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    lib.fill_be_wire_ticks(wire_ptr, SIZE, BASE_PRICE, BASE_QTY)

    want = expected_notional()

    times: list[float] = []
    last_total = 0
    sink = 0
    for r in range(REPEATS):
        t0 = time.perf_counter()
        last_total = int(lib.parse_and_notional(wire_ptr, SIZE))
        times.append(time.perf_counter() - t0)
        assert last_total == want, f"Mismatch: {last_total} != {want}"
        sink ^= (last_total + r)

    st = percentiles(times)
    print(
        f"Wire parse + notional (50M) : "
        f"min {st['min']:.4f} s | p50 {st['p50']:.4f} s | "
        f"p99 {st['p99']:.4f} s | max {st['max']:.4f} s"
    )
    print(f"Verified notional / sink    : {last_total} | {sink}")


if __name__ == "__main__":
    main()