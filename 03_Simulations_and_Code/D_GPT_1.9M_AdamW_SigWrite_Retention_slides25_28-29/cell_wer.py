"""
Write-error rate (WER) of the STT 1T-1MTJ cell vs pulse width, from the SPICE write currents.

Precessional-regime switching probability (Sun 2000; Butler et al. form):
    WER(t_p) = 1 - exp( -(pi^2 Delta / 4) * exp( -2 (i - 1) t_p / tau_D ) ),   i = I_w / I_c0
tau_D is fixed by the same calibration as the SPICE model:  Q_c / I_c0 = tau_D ln(pi / (2 theta_0)),
theta_0 = 1/sqrt(2 Delta).  Device variation: I_c0 ~ Normal(100 uA, sigma) by Monte Carlo.
The SOT cell is not included: its switching dynamics are not described by this STT macrospin form.
Writes results/cellchar_wer.csv
"""
import os, csv, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "res")
IC0, QC, DELTA = 100e-6, 55e-6 * 10e-9, 60.0
THETA0 = 1 / math.sqrt(2 * DELTA)
TAU_D = (QC / IC0) / math.log(math.pi / (2 * THETA0))
CURRENTS = {"STT AP->P": 373.6e-6, "STT P->AP": 218.1e-6}   # SPICE, W = 440 nm, 1.0 V, 27 C (cellchar_temperature.csv)


def wer(tp, i_w, ic0):
    i = i_w / ic0
    x = (math.pi ** 2 * DELTA / 4) * np.exp(-2 * np.maximum(i - 1, 0) * tp / TAU_D)
    return -np.expm1(-x)


rng = np.random.default_rng(0)
rows = []
tps = np.round(np.concatenate([np.arange(0.5, 10, 0.5), np.arange(10, 41, 2)]), 2)
for name, iw in CURRENTS.items():
    for sigma in (0.0, 0.05, 0.10):
        ic = IC0 * (1 + sigma * rng.standard_normal(200000)) if sigma else np.array([IC0])
        for tp in tps:
            w = float(np.mean(wer(tp * 1e-9, iw, ic)))
            rows.append(dict(cell=name, sigma_Ic0=sigma, t_p_ns=tp, WER=w))
with open(os.path.join(RES, "cellchar_wer.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
print(f"tau_D = {TAU_D*1e9:.2f} ns")
for name in CURRENTS:
    for sigma in (0.0, 0.05, 0.10):
        r = [x for x in rows if x["cell"] == name and x["sigma_Ic0"] == sigma]
        w10 = next(x["WER"] for x in r if x["t_p_ns"] == 10)
        t9 = next((x["t_p_ns"] for x in r if x["WER"] <= 1e-9), None)
        print(f"{name} sigma={sigma:.2f}: WER(10 ns)={w10:.2e}, t_p for WER<=1e-9: {t9} ns")
