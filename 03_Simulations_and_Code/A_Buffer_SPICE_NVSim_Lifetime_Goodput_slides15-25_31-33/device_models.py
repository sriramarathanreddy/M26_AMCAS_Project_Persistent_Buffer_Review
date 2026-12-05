"""
Parts B and C - device-level write, retention and endurance models for STT- and SOT-MRAM.

All equations are first-order textbook forms; every constant is an argument so it can be swept.
"""
import numpy as np
from math import comb, log, pi, exp

KB = 1.380649e-23
TAU0 = 1e-9                 # attempt time, s


# ----------------------------------------------------------------------------- retention
def p_bit_flip(t, delta, tau0=TAU0):
    """Neel-Brown retention failure probability of one cell after time t: 1 - exp(-t / (tau0 e^Delta))."""
    return -np.expm1(-t / (tau0 * np.exp(delta)))


def delta_at_T(delta_300, T):
    """First-order temperature scaling of the barrier ratio, Delta = Eb / kT (Eb held constant)."""
    return delta_300 * 300.0 / T


def p_array_uncorrectable(t, delta, bits, n=72, k=64, t_corr=1):
    """Probability that any n-bit ECC word in an array of `bits` data bits has > t_corr flips.
    SECDED(72,64) -> t_corr = 1.  Uses the leading term C(n, t+1) p^(t+1) per word."""
    p = p_bit_flip(t, delta)
    words = bits / k
    return min(1.0, words * comb(n, t_corr + 1) * p ** (t_corr + 1))


def delta_required(t, bits, target=1e-6, n=72, k=64, t_corr=1):
    """Smallest Delta that keeps P(any uncorrectable word) <= target over retention time t."""
    lo, hi = 10.0, 120.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if p_array_uncorrectable(t, mid, bits, n, k, t_corr) > target:
            lo = mid
        else:
            hi = mid
    return hi


# ----------------------------------------------------------------------------- write (STT)
def stt_ic0_scale(delta, delta_ref=60.0):
    """Critical current scales linearly with Delta at fixed damping/polarisation: Ic0 = (4 e alpha kT/hbar eta) Delta."""
    return delta / delta_ref


def stt_wer(t_p, i_over, delta, tau_d=1e-9):
    """Precessional-regime write-error rate (Sun / Butler form):
    WER = 1 - exp(-(pi^2 Delta / 4) exp(-2 (i-1) t_p / tau_d)),  i = I/Ic0 > 1."""
    x = (pi ** 2 * delta / 4.0) * np.exp(-2.0 * (i_over - 1.0) * t_p / tau_d)
    return -np.expm1(-x)


def stt_energy_per_bit(i_w, r_mtj, v_acc, t_p):
    """Cell write energy: I^2 R_MTJ t + I V_access t (current through barrier and access Tx)."""
    return (i_w ** 2 * r_mtj + i_w * v_acc) * t_p


def sot_energy_per_bit(i_w, r_hm, v_acc, t_p):
    """Cell write energy: current flows only through the heavy-metal channel: I^2 R_HM t + I V_access t."""
    return (i_w ** 2 * r_hm + i_w * v_acc) * t_p


def r_heavy_metal(rho_ohm_m, L, W, t):
    return rho_ohm_m * L / (W * t)


def current_limited_write_bw(i_budget, i_w, t_p, verify_s=0.0):
    """Bits/s a die can write when the write-driver / charge-pump budget i_budget limits how many cells
    switch at once:  BW = floor(I_budget / I_w) / (t_p + t_verify)."""
    return np.floor(i_budget / i_w) / (t_p + verify_s)


# ----------------------------------------------------------------------------- endurance
def writes_per_cell(n_ckpt, bytes_per_ckpt, region_bytes, wl_efficiency=1.0):
    """Lifetime writes seen by the most-written cell of a region under wear levelling efficiency eta
    (eta = 1 for a perfect ring/log; eta = region_bytes/hot_bytes for a fixed hot spot)."""
    return n_ckpt * bytes_per_ckpt / (region_bytes * wl_efficiency)


def weibull_fail(n_writes, eta, beta=1.5):
    """Fraction of cells broken down after n_writes cycles: 1 - exp(-(n/eta)^beta)."""
    return -np.expm1(-(np.asarray(n_writes) / eta) ** beta)


def stt_endurance_vs_voltage(v, n_ref=1e10, v_ref=0.5, decades_per_100mV=1.0):
    """Barrier TDDB under unipolar/bipolar pulsing, exponential-V model:
    N_BD(V) = N_ref * 10^((V_ref - V) * decades_per_100mV / 0.1).  Slope is an assumption to sweep."""
    return n_ref * 10 ** ((v_ref - v) * decades_per_100mV / 0.1)


if __name__ == "__main__":
    week = 7 * 86400
    for T in (300, 358):
        print("T", T, "Delta needed for 1 week, 100 GB, SECDED:",
              round(delta_required(week, 100e9 * 8), 1), "(at T, i.e. Delta_300 =",
              round(delta_required(week, 100e9 * 8) * T / 300, 1), ")")
    print("10 years:", round(delta_required(10 * 365 * 86400, 100e9 * 8), 1))
