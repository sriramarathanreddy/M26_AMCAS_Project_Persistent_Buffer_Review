"""
Part B - ngspice write-path transient for 1T-1MTJ STT and 2T SOT cells, PTM 45 nm BSIM4 (level 54).

MTJ macromodel: a resistor that moves from R_start to R_end when the switching charge is delivered.
Precessional switching:  t_sw = Q_c / (I - I_c0),  Q_c = (I_c(10 ns) - I_c0) * 10 ns.
State integrator: dq/dt = u(|I|-I_c0) (|I|-I_c0)/Q_c on a 1 F capacitor  ->  V(q) = 1 at switching.
Seo & Roy (TVLSI 2018) set the targets: STT I_c(10 ns) = 155 uA; SOT I_c(10 ns) = 47 uA through a
667-ohm heavy-metal strip; STT write voltage 1.0 V; SOT 0.12 V (conventional) / 0.96 V (shared-BL, 80 nm Tx).

Sweeps the access-transistor width and writes results/spice_write.csv:
  direction, W_nm, I_write_uA (before switching), t_switch_ns, E_10ns_pJ (supply energy over the 10 ns pulse)

STT has two directions:
  AP->P : BL high, current BL -> MTJ -> drain ... source at SL (ground): full V_GS
  P->AP : SL high, current SL -> Tx -> MTJ -> BL: the Tx source sits on the MTJ node -> source degeneration
"""
import subprocess, os, re, csv, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PTM = os.path.join(HERE, "45nm.pm")

TEMPLATE = """* {title}
.include {ptm}
.param W={w}n VW={vw} VWL={vwl} RS={rs} RE={re} IC0={ic0} QC={qc}
Vwl wl 0 PWL(0 0 0.5n 0 0.6n {{VWL}} 10.6n {{VWL}} 10.7n 0)
Vdrv drv 0 PWL(0 0 0.5n 0 0.6n {{VW}} 10.6n {{VW}} 10.7n 0)
Vsense drv a 0
{netlist}
* switching-charge integrator
Bq 0 q I = (abs(i(Vsense)) > IC0) ? (abs(i(Vsense)) - IC0)/QC : 0
Cq q 0 1
Bp p 0 V = -v(drv)*i(Vdrv)
Bv vm 0 V = {vexpr}
.ic v(q)=0
.control
set noaskquit
tran 5p 12n uic
meas tran ipre AVG i(Vsense) FROM=1n TO=1.5n
meas tran tsw WHEN v(q)=1 RISE=1
meas tran ework INTEG v(p) FROM=0.6n TO=10.6n
meas tran vmtj MAX v(vm) FROM=0.6n TO=10.6n
print ipre tsw ework vmtj
.endc
.end
"""
# STT AP->P: drv=BL. MTJ between a and m, Tx drain m, gate wl, source 0.
STT_APP = """Bmtj a m I = V(a,m)/(RS + (RE-RS)*0.5*(1+tanh((V(q)-1)/0.03)))
M1 m wl 0 0 nmos W={W} L=45n
"""
# STT P->AP: drv=SL drives the Tx drain; Tx source at node m above the MTJ; BL at ground.
STT_PAP = """M1 a wl m 0 nmos W={W} L=45n
Bmtj m 0 I = V(m)/(RS + (RE-RS)*0.5*(1+tanh((V(q)-1)/0.03)))
"""
# SOT: write current WBL -> heavy metal (fixed R) -> write Tx -> SL.  MTJ state does not load the path.
SOT = """Rhm a m 667
M1 m wl 0 0 nmos W={W} L=45n
"""


def run(title, netlist, w, vw, vwl, rs, re_, ic0, qc, vexpr='0'):
    deck = TEMPLATE.format(title=title, ptm=PTM, w=w, vw=vw, vwl=vwl, rs=rs, re=re_, ic0=ic0, qc=qc,
                           netlist=netlist, vexpr=vexpr)
    path = os.path.join(HERE, "deck.cir")
    open(path, "w").write(deck)
    out = subprocess.run(["ngspice", "-b", path], capture_output=True, text=True, timeout=120).stdout
    def g(k):
        m = re.search(rf"^{k}\s*=\s*([-\d.eE+]+)", out, re.M)
        return float(m.group(1)) if m else float("nan")
    return abs(g("ipre")) * 1e6, (g("tsw") - 0.6e-9) * 1e9, g("ework") * 1e12, g("vmtj")


if __name__ == "__main__":
    rows = []
    # STT: Ic(10ns)=155uA (Seo & Roy). Take Ic0 = 100 uA -> Qc = 55 uA * 10 ns.
    # Write-capable pMTJ: RA ~5 ohm um^2 on a 120x40 nm ellipse -> R_P ~1.33 k, TMR 150 % -> R_AP 3.33 k.
    stt_ic0, stt_qc, RP, RAP = 100e-6, 55e-6 * 10e-9, 1330, 3330
    for vw in (1.0, 1.2):
        for w in (150, 200, 300, 440, 600, 800):
            for d, net, rs, re_, vx in (("STT AP->P", STT_APP, RAP, RP, "v(a,m)"), ("STT P->AP", STT_PAP, RP, RAP, "v(m)")):
                i, t, e, vm = run(d, net, w, vw, 1.0, rs, re_, stt_ic0, stt_qc, vx)
                rows.append(dict(cell="STT", direction=d, W_nm=w, V_write=vw, I_write_uA=round(i, 1),
                                 t_switch_ns=round(t, 2), E_10ns_pJ=round(e, 3), V_MTJ_max=round(vm, 3)))
    # SOT: Ic(10ns)=47uA through a 667-ohm W strip; Ic0 = 30 uA -> Qc = 17 uA * 10 ns. No current in the MTJ.
    sot_ic0, sot_qc = 30e-6, 17e-6 * 10e-9
    for vw in (0.12, 0.3):
        for w in (80, 120, 180, 300):
            i, t, e, vm = run("SOT", SOT, w, vw, 1.0, 0, 0, sot_ic0, sot_qc)
            rows.append(dict(cell="SOT", direction="either (bipolar WBL)", W_nm=w, V_write=vw, I_write_uA=round(i, 1),
                             t_switch_ns=round(t, 2), E_10ns_pJ=round(e, 3), V_MTJ_max=0.0))
    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    with open(os.path.join(HERE, "..", "results", "spice_write.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r)
