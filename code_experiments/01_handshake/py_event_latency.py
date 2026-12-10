# py_event_latency.py -- per-event latency in Python, with GC on/off
import gc, random, sys, time

NSYM = 64
alpha = 0.1

# Direct evidence of collector pauses, independent of per-event noise.
_gc_t0 = 0
gc_pauses: list[tuple[int, int]] = []        # (generation, pause_ns)
def _gc_cb(phase: str, info: dict[str, int]) -> None:
    global _gc_t0
    if phase == "start":
        _gc_t0 = time.perf_counter_ns()
    else:
        gc_pauses.append((info["generation"], time.perf_counter_ns() - _gc_t0))
gc.callbacks.append(_gc_cb)

def run(n: int, gc_enabled: bool, ballast: int, period_ns: int):
    # "ballast": a large population of GC-tracked containers, like a real
    # strategy process holding orders, books and cached state.
    _live: list[list[int | str]] = [[i, str(i)] for i in range(ballast)]
    if gc_enabled: gc.enable()
    else:          gc.disable()
    gc.collect()
    ema = [100.0] * NSYM
    last = [100.0] * NSYM
    rnd = random.Random(1)
    syms = [rnd.randrange(NSYM) for _ in range(n)]
    pxs = [100.0 + rnd.random() * 1e-3 for _ in range(n)]
    lat = [0] * n                   # service time: closed loop, what most harnesses report
    olat = [0] * n                  # intended-arrival -> completion: open loop
    kept: list[list[float]] = []    # net container growth is what triggers cyclic GC
    sink = 0.0
    pc = time.perf_counter_ns
    gc_pauses.clear()               # count only collections inside the timed loop
    start = pc() + 1_000_000
    for i in range(n):
        intended = start + i * period_ns
        while pc() < intended:      # busy-wait: emulate a fixed-rate feed
            pass
        t0 = pc()
        k = syms[i]; x = pxs[i]
        ema[k] = alpha * x + (1.0 - alpha) * ema[k]
        sig = ema[k] - last[k]
        last[k] = x
        if sig > 0.001: sink += sig
        rec = [x, sig]              # a tracked container per event ...
        if i & 3 == 0: kept.append(rec)   # ... a quarter of which stay alive
        t1 = pc()
        lat[i] = t1 - t0
        olat[i] = t1 - intended     # late events accrue the wait they would really have seen
    gc.enable()
    return lat, olat, list(gc_pauses)

def report(name: str, lat: list[int]) -> None:
    s = sorted(lat); n = len(s)
    def q(p: float) -> int:
        return s[min(n - 1, int(p * n))]
    print(f"{name:<26} n={n}  p50={q(.5)}ns p99={q(.99)}ns p99.9={q(.999)}ns "
          f"p99.99={q(.9999)}ns max={s[-1]}ns")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    ballast = int(sys.argv[2]) if len(sys.argv) > 2 else 3_000_000
    period_ns = int(sys.argv[3]) if len(sys.argv) > 3 else 2_000
    print(sys.version.split()[0], f"- timer overhead included in every sample; feed period {period_ns} ns")
    for label, enabled in (("gc enabled", True), ("gc disabled", False)):
        lat, olat, pauses = run(n, enabled, ballast, period_ns)
        report(label + " [service]", lat)
        report(label + " [open-loop]", olat)
        worst: dict[int, int] = {}
        for g, ns in pauses:
            worst[g] = max(worst.get(g, 0), ns)
        print(f"  collections in timed loop: {len(pauses)} | "
              f"worst pause per generation (ns): {dict(sorted(worst.items()))}")
