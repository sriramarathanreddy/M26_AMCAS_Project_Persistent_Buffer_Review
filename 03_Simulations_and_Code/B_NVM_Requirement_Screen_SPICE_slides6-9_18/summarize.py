"""Requirement check: SPICE write results + lecture endurance ranges -> persistent-buffer feasibility."""
import csv, os, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
N_CKPT = 3 * 365 * 48          # 3 years, one checkpoint every 30 min
S_GB = 94                      # 405B worst-node shard (GB as in the paper)
I_BUDGET = 100e-3              # write-driver / charge-pump budget per die (paper Sec. VI)

# worst-direction write per technology at the common access device (from nvmcmp_E1; W = 440 nm, SOT 180 nm)
# I = largest write current of the two directions, t = longest write time required, E = worst-op energy per bit
TECH = {
 "STT-MRAM":  dict(I=250.0e-6, t=10e-9,  E=0.76,  V="BL 0.33-0.49 V, WL 1.0 V", endur=(1e12, 1e15), destructive=False),
 "SOT-MRAM":  dict(I=47.3e-6,  t=10e-9,  E=0.046, V="WBL 0.10 V, WL 1.0 V",     endur=(1e12, 1e15), destructive=False),
 "PCM":       dict(I=200.2e-6, t=150e-9, E=26.4,  V="RESET 1.12 V; SET window 1.00-1.10 V", endur=(1e8, 1e9), destructive=False),
 "ReRAM":     dict(I=56.2e-6,  t=20e-9,  E=1.34,  V="RESET needs WL 1.8 V, BL 1.55 V", endur=(1e6, 1e12), destructive=False),
 "FeRAM (HZO 1T1C)": dict(I=72.8e-6, t=10e-9, E=0.104, V="write-1 needs WL 2.5 V, BL/PL 1.65-1.67 V", endur=(1e10, 1e14), destructive=True),
}
NAND = dict(die_MBps=194, endur=(1e3, 1e5))   # SK hynix ISSCC 2023 TLC die (lecture slide 8); P/E range (lecture slide 14)

rows = []
for k, d in TECH.items():
    n = I_BUDGET / d["I"]
    bw = n / d["t"] / 8 / 1e9
    rows.append(dict(tech=k, I_write_uA=round(d["I"] * 1e6, 1), t_write_ns=d["t"] * 1e9, E_bit_pJ=d["E"],
                     bits_in_parallel=int(n), die_BW_GBps=round(bw, 2), dies_for_40GBps=math.ceil(40 / bw),
                     endurance_low=f"{d['endur'][0]:.0e}", C_min_GB_3yr=round(N_CKPT * S_GB / d["endur"][0] * (2 if d["destructive"] else 1), 4),
                     drive=d["V"]))
rows.append(dict(tech="NAND (TLC die)", I_write_uA="", t_write_ns="1e5-1e6", E_bit_pJ="~1000", bits_in_parallel="",
                 die_BW_GBps=NAND["die_MBps"] / 1e3, dies_for_40GBps=math.ceil(40e3 / NAND["die_MBps"]),
                 endurance_low=f"{NAND['endur'][0]:.0e}", C_min_GB_3yr=round(N_CKPT * S_GB / NAND["endur"][0], 1), drive="~20 V program"))
with open(os.path.join(RES, "nvmcmp_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)

# ------------------------------------------------------------------ figure
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
C = {"STT-MRAM": "#4C72B0", "SOT-MRAM": "#6A9FD4", "PCM": "#C4A35A", "ReRAM": "#8C8C8C",
     "FeRAM (HZO 1T1C)": "#7FAE8A", "NAND": "#B07A7A"}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
names = list(TECH)
lab = names + ["NAND (TLC)"]
cols = [C[n] for n in names] + [C["NAND"]]
y = list(range(len(lab)))
# (a) energy per bit
ev = [TECH[n]["E"] for n in names] + [1000]
bars = ax[0].barh(y, ev, color=cols)
bars[-1].set_hatch("///"); bars[-1].set_facecolor("white"); bars[-1].set_edgecolor(C["NAND"])
ax[0].set_yticks(y); ax[0].set_yticklabels(lab); ax[0].invert_yaxis()
ax[0].set_xscale("log"); ax[0].set_xlim(0.02, 2e4)
ax[0].set_xlabel("Worst-op write energy (pJ/bit)")
ax[0].set_title("(a) Cell write energy", fontsize=8)
for i, e in enumerate(ev):
    ax[0].text(e * 1.15, i, (f"{e:g}" if i < len(names) else "~nJ"), va="center", fontsize=7)
# (b) die bandwidth under 100 mA
bws = [r["die_BW_GBps"] for r in rows]
ax[1].barh(y, bws, color=cols)
ax[1].set_xscale("log"); ax[1].set_xlim(0.05, 300)
ax[1].set_xlabel("Write bandwidth per die (GB/s)")
ax[1].set_title("(b) 100 mA write-current budget", fontsize=8)
for i, b in enumerate(bws):
    ax[1].text(b * 1.15, i, f"{b:.2g}", va="center", fontsize=7)
# (c) endurance range vs requirement
ends = [TECH[n]["endur"] for n in names] + [NAND["endur"]]
for i, (lo, hi) in enumerate(ends):
    ax[2].plot([lo, hi], [i, i], lw=7, color=cols[i], solid_capstyle="butt")
ax[2].set_xscale("log"); ax[2].set_xlim(1e2, 1e16)
for x, txt, ls in ((1.2e6, "4 GB ring", "--"), (7.7e7, "64 MB ring", ":"), (4.9e9, "fixed pointer", "-.")):
    ax[2].axvline(x, color="k", lw=0.8, ls=ls, label=txt)
ax[2].legend(loc="upper left", fontsize=6, frameon=False, handlelength=2.2)
ax[2].set_xlabel("Endurance (cycles), lecture range")
ax[2].set_title("(c) Endurance vs. need", fontsize=8)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(RES, "fig_nvm_compare.png"), dpi=220)
fig.savefig(os.path.join(RES, "fig_nvm_compare.pdf"))
