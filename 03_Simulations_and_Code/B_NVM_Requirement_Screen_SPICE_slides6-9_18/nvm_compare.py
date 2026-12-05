"""
Like-for-like write-path comparison of candidate persistent-buffer cells in ngspice (PTM 45 nm BSIM4).

Every cell uses the same access device: PTM 45 nm NMOS, L = 45 nm, word line 1.0 V unless stated.
The storage element is a behavioural model calibrated to mid-range values of the EC2.414 lecture table
(Emerging NVMs, slide 14) and to a published device per technology:

  STT-MRAM  1T-1MTJ   I_c0 100 uA, 155 uA switches in 10 ns, R_P 1.33k, TMR 150 %        (Seo & Roy; as before)
  SOT-MRAM  2T        heavy metal 667 ohm, I_c0 30 uA, 47 uA in 10 ns                      (Seo & Roy; as before)
  PCM       1T1R GST  R_cryst 5k, R_amorph 1M, threshold switching V_th 0.9 V, R_on 5k,
                      electro-thermal node: R_th 3e6 K/W, tau_th 2 ns,
                      melt at dT = 600 K (RESET), crystallise for 300 K <= dT < 600 K with tau_set 100 ns
                      -> RESET current ~200 uA (Wong et al., Proc. IEEE 2010: 0.1-1 mA typical)
  ReRAM     1T1R HfOx R_LRS 20k, R_HRS 200k; voltage-driven ionic kinetics
                      SET  ds/dt = (1-s) exp((V - 0.7)/0.1) / 290 ns for V > 0.7 V (s crosses 0.5 in 10 ns at 1.0 V)
                      RESET ds/dt = -s exp((|V| - 0.9)/0.1) / 290 ns for V < -0.9 V (10 ns at -1.2 V)
                      (Wong et al., Proc. IEEE 2012: ~1 V, ~10 ns, LRS kOhm-tens of kOhm)
  FeRAM     1T1C HZO  A = 0.20 um^2, 2P_r = 40 uC/cm^2 (switched charge 80 fC), C_lin 5.3 fF (eps_r 30, 10 nm)
                      V_c 0.8 V, switching time tau(V) = 0.05 ns * exp(8.29 / |V|)  (5 ns at 1.8 V, 50 ns at 1.2 V)
                      (Okuno et al., IEDM 2023 1.8 V 1 Mb HZO 1T1C; Okuno et al., JEDS 2022, 0.20 um^2 caps)

Outputs (results/nvmcmp_*.csv):
  E1 worst-direction write at a common access width (440 nm): lowest drive, current, time, energy
  E2 lowest drive vs access width for every write operation
  E3 FeRAM destructive read: bit-line signal and polarisation after the read
"""
import subprocess, os, re, csv, math

HERE = os.path.dirname(os.path.abspath(__file__))
PTM = os.path.join(HERE, "45nm.pm")
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def run(deck, name="cmp_deck.cir"):
    path = os.path.join(HERE, name)
    open(path, "w").write(deck)
    return subprocess.run(["ngspice", "-b", path], capture_output=True, text=True, timeout=300).stdout


def meas(out, k):
    m = re.search(rf"^{k}\s*=\s*([-\d.eE+]+)", out, re.M)
    return float(m.group(1)) if m else float("nan")


def pulse(v, tp, t0=0.5e-9, tr=0.1e-9, tf=0.1e-9):
    return f"PWL(0 0 {t0} 0 {t0+tr} {v} {t0+tr+tp} {v} {t0+tr+tp+tf} 0)"


# ------------------------------------------------------------------------------------- device models
def mtj(top, bot):
    """STT MTJ (P = 0, AP = 1), same calibration as characterize_cell.py."""
    RP, TMR, IC0, QC, VH = 1330.0, 1.50, 100e-6, 55e-6 * 10e-9, 0.5
    k = 0.5 / QC
    return f"""Vm {top} {top}_m 0
Br {top}_m {bot} I = V({top}_m,{bot}) / ({RP} * (1 + {TMR} * 0.5*(1+tanh((V(s)-0.5)/0.001)) / (1 + (V({top}_m,{bot})/{VH})^2)))
Bq 0 s I = ((i(Vm) > {IC0}) && (V(s) > 0)) ? -(i(Vm) - {IC0})*{k} : (((i(Vm) < -{IC0}) && (V(s) < 1)) ? (-i(Vm) - {IC0})*{k} : 0)
Bc 0 s I = (((V(s) >= 0.499) && (V(s) < 0.6) && (i(Vm) < 0)) ? 5e8 : 0) - (((V(s) <= 0.501) && (V(s) > 0.4) && (i(Vm) > 0)) ? 5e8 : 0)
Cs s 0 1
"""


def pcm(top, bot):
    """GST mushroom cell. s: 0 crystalline (SET), 1 amorphous (RESET). ts: threshold-switched latch. T: temperature rise (V = K)."""
    Rc, Ra, Ron, Vth, Ih = 5e3, 1e6, 5e3, 0.9, 10e-6
    Rth, tau = 3e6, 2e-9
    Cth = tau / Rth
    return f"""Vm {top} {top}_m 0
Br {top}_m {bot} I = V({top}_m,{bot}) * ((1-V(s))/{Rc} + V(s)*(V(ts)/{Ron} + (1-V(ts))/{Ra}))
Bts 0 ts I = ((abs(V({top}_m,{bot})) > {Vth}) && (V(ts) < 1)) ? 5e9*(1-V(ts)) : (((abs(i(Vm)) < {Ih}) && (V(ts) > 0)) ? -5e9*V(ts) : 0)
Cts ts 0 1
Bp 0 T I = abs(V({top}_m,{bot}) * i(Vm)) * {Rth}
Rt T 0 1
Ct T 0 {tau}
Bs 0 s I = ((V(T) >= 600) && (V(s) < 1)) ? 2e9*(1-V(s)) : (((V(T) >= 300) && (V(T) < 600) && (V(s) > 0)) ? -1e7 : 0)
Cs s 0 1
"""
# note: thermal node is scaled: dT/dt = (P*Rth - T)/tau, i.e. a 1-ohm resistor and a tau-farad capacitor


def rram(top, bot):
    """HfOx filamentary cell. s: 0 HRS, 1 LRS. SET for V(top,bot) > 0.7 V, RESET for < -0.9 V."""
    Rl, Rh = 20e3, 200e3
    return f"""Vm {top} {top}_m 0
Br {top}_m {bot} I = V({top}_m,{bot}) * (V(s)/{Rl} + (1-V(s))/{Rh})
Bs 0 s I = (V({top}_m,{bot}) > 0.7) ? (1-V(s))*exp(min((V({top}_m,{bot})-0.7)/0.1, 30))/290e-9 : ((V({top}_m,{bot}) < -0.9) ? -V(s)*exp(min((-V({top}_m,{bot})-0.9)/0.1, 30))/290e-9 : 0)
Cs s 0 1
"""


def fecap(top, bot):
    """HZO ferroelectric capacitor. s = polarisation p in [-1, 1]; switched charge P_r*A per unit dp."""
    A_cm2 = 0.20e-8
    PrA = 20e-6 * A_cm2           # 40 fC
    Clin = 8.854e-12 * 30 * 0.20e-12 / 10e-9
    Vc = 0.8
    rate = (f"((V({top},{bot}) > {Vc}) && (V(s) < 1)) ? (1-V(s))/(0.05e-9*exp(8.29/max(abs(V({top},{bot})),0.1))) : "
            f"(((V({top},{bot}) < -{Vc}) && (V(s) > -1)) ? (-1-V(s))/(0.05e-9*exp(8.29/max(abs(V({top},{bot})),0.1))) : 0)")
    return f"""Vm {top} {top}_m 0
Cl {top}_m {bot} {Clin:.4e}
Bsw {top}_m {bot} I = {PrA} * ({rate})
Bs 0 s I = {rate}
Cs s 0 1
"""


NMOS = "nmos W={w}n L=45n"


# ------------------------------------------------------------------------------------- write operations
# Each returns (netlist, initial state, switching condition, list of driven sources whose energy counts)
def op_netlist(op, vd, tp, w, vwl=1.0):
    wl = f"Vwl wl 0 {pulse(vwl, tp)}\n"
    if op == "STT P->AP":        # SL high through the transistor (source on MTJ node): worst direction
        net = f"Vd d 0 {pulse(vd, tp)}\n{wl}M1 d wl m 0 {NMOS.format(w=w)}\n" + mtj("bl", "m") + "Vbl bl 0 0\n"
        return net, 0, "v(s)=0.5 RISE=1", ["Vd"]
    if op == "STT AP->P":
        net = f"Vd d 0 {pulse(vd, tp)}\n{wl}" + mtj("d", "m") + f"M1 m wl 0 0 {NMOS.format(w=w)}\n"
        return net, 1, "v(s)=0.5 FALL=1", ["Vd"]
    if op == "SOT":
        k = 0.5 / (17e-6 * 10e-9)
        net = (f"Vd d 0 {pulse(vd, tp)}\n{wl}Vm d a 0\nRhm a m 667\nM1 m wl 0 0 {NMOS.format(w=w)}\n"
               f"Bq 0 s I = ((abs(i(Vm)) > 30e-6) && (V(s) < 1)) ? (abs(i(Vm)) - 30e-6)*{k} : 0\nCs s 0 1\n")
        return net, 0, "v(s)=0.5 RISE=1", ["Vd"]
    if op == "PCM RESET":        # unipolar: BL -> cell -> transistor -> GND
        net = f"Vd d 0 {pulse(vd, tp, tf=2e-9)}\n{wl}" + pcm("d", "m") + f"M1 m wl 0 0 {NMOS.format(w=w)}\n"
        return net, 0, "v(s)=0.5 RISE=1", ["Vd"]
    if op == "PCM SET":
        net = f"Vd d 0 {pulse(vd, tp, tf=2e-9)}\n{wl}" + pcm("d", "m") + f"M1 m wl 0 0 {NMOS.format(w=w)}\n"
        return net, 1, "v(s)=0.5 FALL=1", ["Vd"]
    if op == "ReRAM SET":        # BL high, transistor at the bottom (compliance)
        net = f"Vd d 0 {pulse(vd, tp)}\n{wl}" + rram("d", "m") + f"M1 m wl 0 0 {NMOS.format(w=w)}\n"
        return net, 0, "v(s)=0.5 RISE=1", ["Vd"]
    if op == "ReRAM RESET":      # SL high through the transistor: source on the cell node (worst direction)
        net = f"Vd d 0 {pulse(vd, tp)}\n{wl}M1 d wl m 0 {NMOS.format(w=w)}\n" + rram("bl", "m") + "Vbl bl 0 0\n"
        return net, 1, "v(s)=0.5 FALL=1", ["Vd"]
    if op == "FeRAM write 1":    # BL high, PL 0: cell node charged through the NMOS (loses V_th)
        net = f"Vd d 0 {pulse(vd, tp)}\n{wl}M1 d wl x 0 {NMOS.format(w=w)}\n" + fecap("x", "pl") + "Vpl pl 0 0\n"
        return net, -1, "v(s)=0 RISE=1", ["Vd"]
    if op == "FeRAM write 0":    # BL 0, PL pulsed high: NMOS pulls the cell node to 0
        net = f"Vd d 0 0\n{wl}M1 d wl x 0 {NMOS.format(w=w)}\n" + fecap("x", "pl") + f"Vpl pl 0 {pulse(vd, tp)}\n"
        return net, 1, "v(s)=0 FALL=1", ["Vpl"]
    raise ValueError(op)


def write_once(op, vd, tp, w, vwl=1.0, t_stop=None):
    net, s0, cond, srcs = op_netlist(op, vd, tp, w, vwl)
    t_end = 0.6e-9 + tp
    tsim = t_end + 6e-9
    pw = " + ".join(f"(-v({'d' if s == 'Vd' else 'pl'})*i({s}))" for s in srcs)
    stop = t_stop if t_stop else t_end
    extra = "\n.ic v(ts)=0 v(T)=0" if op.startswith("PCM") else ""
    step = "20p" if tp < 60e-9 else "100p"
    deck = f"""* {op}
.include {PTM}
{net}
Bpw pw 0 V = {pw}
.ic v(s)={s0}{extra}
.control
set noaskquit
tran {step} {tsim} uic
meas tran ipk MAX i(Vm) FROM=0.6n TO={t_end}
meas tran imn MIN i(Vm) FROM=0.6n TO={t_end}
meas tran tsw WHEN {cond}
meas tran efull INTEG v(pw) FROM=0.5n TO={t_end + 0.1e-9}
meas tran estop INTEG v(pw) FROM=0.5n TO={stop}
meas tran sfin FIND v(s) AT={tsim - 0.1e-9}
print ipk imn tsw efull estop sfin
.endc
.end
"""
    out = run(deck)
    tsw = meas(out, "tsw")
    tsw = tsw - 0.6e-9 if tsw == tsw else float("nan")
    ipk = max(abs(meas(out, "ipk")), abs(meas(out, "imn")))
    return dict(I=ipk, tsw=tsw, E=meas(out, "efull"), Estop=meas(out, "estop"), sfin=meas(out, "sfin"))


def success(op, r, tp):
    if r["tsw"] != r["tsw"] or r["tsw"] > tp:
        return False
    target = {"STT P->AP": 1, "STT AP->P": 0, "SOT": 1, "PCM RESET": 1, "PCM SET": 0,
              "ReRAM SET": 1, "ReRAM RESET": 0, "FeRAM write 1": 1, "FeRAM write 0": -1}[op]
    return abs(r["sfin"] - target) < 0.5


def min_drive(op, tp, w, lo=0.05, hi=3.0, vwl=1.0, iters=12):
    if not success(op, write_once(op, hi, tp, w, vwl), tp):
        return float("nan")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if success(op, write_once(op, mid, tp, w, vwl), tp):
            hi = mid
        else:
            lo = mid
    return hi


def pcm_set_window(w, vwl=1.0, vmin=0.9, vmax=3.0, step=0.05):
    """PCM SET is not monotonic in drive (too much current re-melts the cell): scan for the working window."""
    ok = []
    v = vmin
    while v <= vmax + 1e-9:
        if success("PCM SET", write_once("PCM SET", v, TP["PCM SET"], w, vwl), TP["PCM SET"]):
            ok.append(round(v, 3))
        v += step
    return (ok[0], ok[-1]) if ok else (float("nan"), float("nan"))


def save(name, rows):
    with open(os.path.join(RES, f"nvmcmp_{name}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# target pulse per operation (lecture slide 14 write-time ranges, mid values)
TP = {"STT P->AP": 10e-9, "STT AP->P": 10e-9, "SOT": 10e-9, "PCM RESET": 20e-9, "PCM SET": 150e-9,
      "ReRAM SET": 20e-9, "ReRAM RESET": 20e-9, "FeRAM write 1": 10e-9, "FeRAM write 0": 10e-9}

if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["E1", "E2", "E3"]

    if "E1" in which:
        rows = []
        for op in TP:
            w = 180 if op == "SOT" else 440
            for vwl in ((1.0, 1.8, 2.5) if op in ("FeRAM write 1", "ReRAM RESET") else (1.0,)):
                v = pcm_set_window(w, vwl)[0] if op == "PCM SET" else min_drive(op, TP[op], w, vwl=vwl)
                if v == v:
                    r = write_once(op, v, TP[op], w, vwl)
                    r2 = write_once(op, v, TP[op], w, vwl, t_stop=0.6e-9 + r["tsw"] + 1e-9)
                    rows.append(dict(op=op, W_nm=w, V_WL=vwl, t_pulse_ns=TP[op] * 1e9, V_drive_min=round(v, 3),
                                     I_peak_uA=round(r["I"] * 1e6, 1), t_sw_ns=round(r["tsw"] * 1e9, 2),
                                     E_pulse_pJ=round(r["E"] * 1e12, 3), E_terminated_pJ=round(r2["Estop"] * 1e12, 3)))
                else:
                    rows.append(dict(op=op, W_nm=w, V_WL=vwl, t_pulse_ns=TP[op] * 1e9, V_drive_min="> 3.0",
                                     I_peak_uA="", t_sw_ns="no switch", E_pulse_pJ="", E_terminated_pJ=""))
                print(rows[-1], flush=True)
        save("E1_common_access", rows)

    if "E2" in which:
        rows = []
        for op in TP:
            for w in (180, 300, 440, 600, 880):
                vwl = 2.5 if op == "FeRAM write 1" else (1.8 if op == "ReRAM RESET" else 1.0)
                if op == "PCM SET":
                    lo_, hi_ = pcm_set_window(w, vwl)
                    rows.append(dict(op=op, W_nm=w, V_WL=vwl, V_drive_min=lo_ if lo_ == lo_ else "none",
                                     V_drive_max=hi_ if hi_ == hi_ else "none"))
                else:
                    v = min_drive(op, TP[op], w, vwl=vwl, iters=10)
                    rows.append(dict(op=op, W_nm=w, V_WL=vwl, V_drive_min=round(v, 3) if v == v else "> 3.0",
                                     V_drive_max=""))
                print(rows[-1], flush=True)
        save("E2_drive_vs_width", rows)


def feram_read(state, cbl=100e-15, vpl=1.8, vwl=2.5, tp=10e-9):
    """Destructive read: BL precharged to 0 V and floated, plate pulsed high; the switched charge sets the BL voltage."""
    deck = f"""* FeRAM read state {state}
.include {PTM}
Vwl wl 0 {pulse(vwl, tp)}
Cbl d 0 {cbl}
M1 d wl x 0 nmos W=440n L=45n
{fecap('x', 'pl')}
Vpl pl 0 {pulse(vpl, tp)}
.ic v(s)={state} v(d)=0 v(x)=0
.control
set noaskquit
tran 20p {tp + 3e-9} uic
meas tran vbl FIND v(d) AT={tp + 0.5e-9}
meas tran sfin FIND v(s) AT={tp + 2.5e-9}
meas tran epl INTEG v(pw) FROM=0.5n TO={tp + 0.7e-9}
print vbl sfin epl
.endc
.end
""".replace("{fecap", "{fecap")
    deck = deck.replace("Vpl pl 0", "Bpw pw 0 V = -v(pl)*i(Vpl)\nVpl pl 0")
    out = run(deck)
    return meas(out, "vbl"), meas(out, "sfin"), meas(out, "epl")


if __name__ == "__main__" and "E3" in (__import__("sys").argv[1:] or ["E1", "E2", "E3"]):
    rows = []
    for st in (1, -1):
        vbl, sfin, e = feram_read(st)
        rows.append(dict(stored_p=st, V_BL_mV=round(vbl * 1e3, 1), p_after_read=round(sfin, 3),
                         destroyed=("yes" if abs(sfin - st) > 0.5 else "no"), E_read_pJ=round(e * 1e12, 3)))
        print(rows[-1], flush=True)
    rows.append(dict(stored_p="signal", V_BL_mV=round(rows[0]["V_BL_mV"] - rows[1]["V_BL_mV"], 1),
                     p_after_read="", destroyed="", E_read_pJ=""))
    save("E3_feram_read", rows)
