# code_experiments/02_memory/bench_aos_soa.py
import ctypes
import math
import subprocess
import time
import numpy as np

SIZE = 50_000_000
REPEATS = 100
BASE_PRICE = 1_002_500  # $100.2500 scaled by 1e4
BASE_QTY = 100


class TickAoS(ctypes.Structure):
    _fields_ = [
        ("ts_ns", ctypes.c_uint64),
        ("order_id", ctypes.c_uint64),
        ("price_scaled", ctypes.c_int64),
        ("qty", ctypes.c_uint32),
        ("symbol_idx", ctypes.c_uint16),
        ("side", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
    ]


class TickSoA(ctypes.Structure):
    _fields_ = [
        ("price_scaled", ctypes.POINTER(ctypes.c_int64)),
        ("qty", ctypes.POINTER(ctypes.c_uint32)),
        ("ts_ns", ctypes.POINTER(ctypes.c_uint64)),
    ]


def build_lib() -> ctypes.CDLL:
    so_path = "./aos_soa_bench.so"
    subprocess.run(
        [
            "g++", "-std=c++20", "-O3", "-march=native",
            "-shared", "-fPIC", "-o", so_path, "aos_soa_bench.cpp",
        ],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    aos_p = ctypes.POINTER(TickAoS)
    i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.fill_aos_ticks.argtypes = [
        aos_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_uint32
    ]

    lib.notional_aos.argtypes = [aos_p, ctypes.c_size_t]
    lib.notional_aos.restype = ctypes.c_int64

    lib.notional_soa.argtypes = [TickSoA, ctypes.c_size_t]
    lib.notional_soa.restype = ctypes.c_int64

    lib.sum_px_aos.argtypes = [aos_p, ctypes.c_size_t]
    lib.sum_px_aos.restype = ctypes.c_int64

    lib.sum_px_soa.argtypes = [i64_p, ctypes.c_size_t]
    lib.sum_px_soa.restype = ctypes.c_int64
    return lib


def percentiles(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    n = len(s)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return s[idx]

    return {"min": s[0], "p50": pct(0.50), "p99": pct(0.99), "max": s[-1]}


def fmt_stats(st: dict[str, float]) -> str:
    return (
        f"min {st['min']:.4f} s | p50 {st['p50']:.4f} s | "
        f"p99 {st['p99']:.4f} s | max {st['max']:.4f} s"
    )


def main() -> None:
    assert ctypes.sizeof(TickAoS) == 32, (
        f"Unexpected size: {ctypes.sizeof(TickAoS)}"
    )
    lib = build_lib()

    idx = np.arange(SIZE, dtype=np.int64)
    px_arr = (BASE_PRICE + (idx % 1024) * 5).astype(np.int64)
    qty_arr = (BASE_QTY + (idx % 250)).astype(np.uint32)
    ts_arr = idx.astype(np.uint64)

    want_notional = int((px_arr * qty_arr.astype(np.int64)).sum())
    want_px_sum = int(px_arr.sum())

    soa = TickSoA(
        price_scaled=px_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        qty=qty_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ts_ns=ts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )

    aos_buf = (TickAoS * SIZE)()
    lib.fill_aos_ticks(aos_buf, SIZE, BASE_PRICE, BASE_QTY)

    sink = 0

    t_notional_aos: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        val = int(lib.notional_aos(aos_buf, SIZE))
        t_notional_aos.append(time.perf_counter() - t0)
        assert val == want_notional, f"Notional AoS mismatch: {val}"
        sink ^= val

    t_notional_soa: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        val = int(lib.notional_soa(soa, SIZE))
        t_notional_soa.append(time.perf_counter() - t0)
        assert val == want_notional, f"Notional SoA mismatch: {val}"
        sink ^= val

    t_px_aos: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        val = int(lib.sum_px_aos(aos_buf, SIZE))
        t_px_aos.append(time.perf_counter() - t0)
        assert val == want_px_sum, f"Price AoS mismatch: {val}"
        sink ^= val

    t_px_soa: list[float] = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        val = int(lib.sum_px_soa(soa.price_scaled, SIZE))
        t_px_soa.append(time.perf_counter() - t0)
        assert val == want_px_sum, f"Price SoA mismatch: {val}"
        sink ^= val

    print(f"Notional AoS (32B struct) : {fmt_stats(percentiles(t_notional_aos))}")
    print(f"Notional SoA (2 cols)     : {fmt_stats(percentiles(t_notional_soa))}")
    print(f"Price-only AoS (32B stride) : {fmt_stats(percentiles(t_px_aos))}")
    print(f"Price-only SoA ( 8B stride) : {fmt_stats(percentiles(t_px_soa))}")
    print(f"Verified notional / px sum  : {want_notional} | {want_px_sum}")
    print(f"Checksum sink               : {sink}")


if __name__ == "__main__":
    main()