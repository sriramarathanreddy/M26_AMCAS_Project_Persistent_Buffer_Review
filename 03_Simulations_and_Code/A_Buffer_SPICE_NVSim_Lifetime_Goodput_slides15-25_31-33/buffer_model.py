"""
Part A - buffer sizing and backpressure.

1. Closed forms (fluid queue, Reich's formula)
2. Time-stepped fluid simulation of a chunked ring buffer with a bursty (GC-stalling) downstream.
"""
import numpy as np
from params import GB


# ----------------------------------------------------------------------------- closed forms
def c_required_burst(S, r_in, r_out):
    """Capacity that makes a single burst of S bytes stall-free: S (1 - r_out/r_in)^+ ."""
    return S * max(0.0, 1.0 - r_out / r_in)


def t_accept(S, C, r_in, r_out):
    """Time until the producer has handed all S bytes to the buffer (=producer stall if synchronous).
    A(t) = min(r_in t, C + r_out t)  ->  T = max(S/r_in, (S-C)/r_out)."""
    return max(S / r_in, (S - C) / r_out) if S > C else S / r_in


def t_durable_parallel(S, C, b_mram, r_out):
    """Durable-copy time when a persistent buffer (capacity C, write BW b_mram) and the SSD are
    both fed from DRAM staging in parallel.  Durable bytes D(t) = min((b+r)t, C + r t)."""
    return max(S / (b_mram + r_out), (S - C) / r_out) if S > C else S / (b_mram + r_out)


def reich_capacity(r_in, r_out, dt):
    """Reich's formula on sampled rate traces: C = max_t max_{s<=t} sum_s^t (r_in - r_out) dt."""
    x = np.cumsum((np.asarray(r_in) - np.asarray(r_out)) * dt)
    return float(np.max(x - np.minimum.accumulate(np.minimum(x, 0.0))))


# ----------------------------------------------------------------------------- simulation
def gc_rate_trace(r_nom, T, dt, p_enter=0.02, mean_len=0.08, depth=0.3, seed=0):
    """Two-state Markov-modulated downstream rate: nominal, or a garbage-collection / contention dip
    to depth*r_nom.  p_enter is the per-second rate of entering a dip, mean_len its mean length (s)."""
    rng = np.random.default_rng(seed)
    n = int(np.ceil(T / dt))
    r = np.full(n, r_nom)
    i = 0
    while i < n:
        gap = rng.exponential(1.0 / p_enter) if p_enter > 0 else T
        i += int(gap / dt)
        L = int(rng.exponential(mean_len) / dt) + 1
        r[i:i + L] = depth * r_nom
        i += L
    return r


def simulate_ring(S, C, chunk, r_in, b_mram, r_out_trace, dt=1e-3, commit_per_chunk=2e-6):
    """Chunked ring buffer between a producer and an SSD flusher.

    Producer offers r_in, MRAM accepts at most b_mram, and only whole free chunks (slots) can be filled.
    Flusher drains at r_out_trace[t].  Returns stall time, peak occupancy, accept time, drain time."""
    n_slots = max(1, int(C // chunk))
    cap = n_slots * chunk
    produced = 0.0      # bytes accepted into the buffer
    flushed = 0.0       # bytes persisted on SSD (slots freed)
    t = 0.0
    k = 0
    peak = 0.0
    blocked = 0.0
    t_accept_done = None
    w_in = min(r_in, b_mram)
    # each chunk also pays a commit record (us) - modelled as lost producer time
    commit_overhead = (S / chunk) * commit_per_chunk
    while flushed < S - 1:
        r_out = r_out_trace[min(k, len(r_out_trace) - 1)]
        occ = produced - flushed
        # producer: may only fill free space (slot granularity)
        if produced < S:
            free = cap - occ
            free_slots_bytes = np.floor(free / chunk) * chunk if free >= chunk else 0.0
            # the slot being filled counts as reserved
            want = w_in * dt
            got = min(want, S - produced, free_slots_bytes + (chunk - (produced % chunk)) % chunk)
            if got < want * 0.999 and produced + got < S:
                blocked += dt * (1 - got / want)
            produced += got
            if produced >= S - 1 and t_accept_done is None:
                t_accept_done = t + dt
        # flusher drains only completed chunks
        complete = np.floor(produced / chunk) * chunk if produced < S else produced
        flushed = min(complete, flushed + r_out * dt)
        peak = max(peak, produced - flushed)
        t += dt
        k += 1
        if t > 3600:
            break
    return dict(stall_s=blocked + commit_overhead, peak_GB=peak / GB, t_accept_s=t_accept_done,
                t_drain_s=t, n_slots=n_slots)


if __name__ == "__main__":
    from params import WORKLOADS, R_SSD_LOCAL, R_D2H
    S = WORKLOADS["405B"]["per_node_max"]
    for C in [1, 4, 16, 64, 94]:
        print(C, "GB:", t_accept(S, C * GB, 40 * GB, R_SSD_LOCAL))
