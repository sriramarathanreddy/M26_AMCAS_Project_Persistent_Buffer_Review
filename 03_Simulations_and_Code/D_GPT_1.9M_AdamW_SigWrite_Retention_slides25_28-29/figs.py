"""Figures for the eval: (1) real AdamW state bit statistics, (2) significance-aware writes."""
import os, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "res")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"bf16": "#C4A35A", "master": "#4C72B0", "m": "#7FAE8A", "v": "#B07A7A", "all": "#444444"}
d = json.load(open(os.path.join(RES, "flips.json")))

# ---------------------------------------------------------------- Fig A: bit statistics of the full AdamW state
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
pb = d["per_bit_2000_2100"]
for k, lab in (("master", "fp32 master"), ("m", "Adam m"), ("v", "Adam v")):
    ax[0].plot(range(32), np.array(pb[k]) * 100, marker="o", ms=2, lw=1, color=COL[k], label=lab)
ax[0].axvspan(-0.5, 15.5, color="#4C72B0", alpha=0.07)
ax[0].text(7.5, 56, "low 16 mantissa bits", ha="center", fontsize=6.5)
ax[0].set_xlabel("Bit position (0 = LSB, 31 = sign)")
ax[0].set_ylabel("Bits changed (%)")
ax[0].set_ylim(0, 62); ax[0].set_xlim(-0.5, 31.5)
ax[0].set_title("(a) Per-bit change, steps 2000→2100", fontsize=8)
ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
rows = [r for r in d["interval_phase"] if r["start"] == 2000]
iv = [r["interval"] for r in rows]
for k, lab in (("m", "Adam m"), ("v", "Adam v"), ("master", "fp32 master"), ("bf16", "bf16 weights"), ("byte_weighted", "full state")):
    ax[1].plot(iv, [r[k] * 100 for r in rows], marker="o", ms=2.5, lw=1.2 if k == "byte_weighted" else 1,
               color=COL.get(k, COL["all"]), ls="-" if k != "byte_weighted" else "--", label=lab)
ax[1].set_xscale("log"); ax[1].set_xticks([50, 100, 200, 500, 1000]); ax[1].set_xticklabels(["50", "100", "200", "500", "1k"])
ax[1].set_xlabel("Checkpoint interval (steps)")
ax[1].set_ylabel("Bits changed (%)"); ax[1].set_ylim(0, 50)
ax[1].set_title("(b) Change vs. interval", fontsize=8)
ax[1].legend(frameon=False, fontsize=6, loc="lower right", ncol=2)
rg = d["ring"]
ax[2].plot([r["C_over_S"] for r in rg], [r["ctw_saving"] * 100 for r in rg], marker="o", ms=3, color="#4C72B0")
ax[2].set_xscale("log", base=2)
ax[2].set_xlabel("Ring capacity C / checkpoint S")
ax[2].set_ylabel("Cell writes avoided by\ncompare-then-write (%)")
ax[2].set_ylim(40, 70)
ax[2].annotate("C = S (home layout): 62.6%", xy=(1, 62.6), xytext=(1/128, 67), fontsize=6.5,
               arrowprops=dict(arrowstyle="->", lw=0.6))
ax[2].text(1/128, 47, "C < S or C = 1.5S: word overwrites\nunrelated data -> 52-58%", fontsize=6.2)
ax[2].set_title("(c) Saving vs. ring size", fontsize=8)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(RES, "fig_adamw_bits.png"), dpi=220)
fig.savefig(os.path.join(RES, "fig_adamw_bits.pdf"))

# ---------------------------------------------------------------- Fig B: significance-aware writes
runs = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, "sig_*.json")) if "summary" not in f}
if runs:
    ref = json.load(open(os.path.join(os.path.dirname(RES), "train_log.json")))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    order = ["exact", "noise_seed1", "k12_10ns", "k16_10ns", "k16_6ns", "k16_4ns", "k20_4ns", "k16_skip", "k20_skip", "k23_skip"]
    lab = {"exact": "exact restore", "noise_seed1": "exact, other data order", "k12_10ns": "k=12, 10 ns", "k16_10ns": "k=16, 10 ns",
           "k16_6ns": "k=16, 6 ns", "k16_4ns": "k=16, 4 ns", "k20_4ns": "k=20, 4 ns", "k16_skip": "k=16, not written",
           "k20_skip": "k=20, not written", "k23_skip": "k=23, not written"}
    base = {x["step"]: x["val"] for x in runs["exact"]["log"]}
    cm = plt.get_cmap("viridis")
    for i, n in enumerate([o for o in order if o in runs and o != "exact"]):
        L = runs[n]["log"]
        ax[0].plot([x["step"] for x in L], [x["val"] - base[x["step"]] for x in L], lw=1, marker="o", ms=2,
                   color="#999999" if n == "noise_seed1" else cm(i / len(order)), ls="--" if n == "noise_seed1" else "-",
                   label=lab[n])
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("Training step after restore at 2000")
    ax[0].set_ylabel("Δ validation loss vs. exact\nrestore (nats/byte)")
    ax[0].set_title("(a) Resume after significance-aware write", fontsize=8)
    ax[0].legend(frameon=False, fontsize=5.6, ncol=2, loc="upper right")
    json.dump({n: dict(d2000=runs[n]["log"][0]["val"] - base[2000], d3000=runs[n]["log"][-1]["val"] - base[3000]) for n in runs},
              open(os.path.join(RES, "sig_summary.json"), "w"), indent=1)
    # (b) saving vs pulse, weighted by the measured flip share of the low k bits
    share = {}
    for k in (12, 16, 20):
        tot = sum(sum(pb[t]) for t in ("master", "m", "v"))
        share[k] = sum(sum(pb[t][:k]) for t in ("master", "m", "v")) / tot
    t_safe = 24.0
    for k, c in ((12, "#6A9FD4"), (16, "#4C72B0"), (20, "#2B4C7E")):
        tps = [10, 6, 4, 0]
        sav = [share[k] * (1 - tp / t_safe) * 100 for tp in tps]
        ax[1].plot(["10", "6", "4", "not\nwritten"], sav, marker="o", ms=3, color=c, label=f"low {k} bits ({share[k]*100:.0f}% of flips)")
    ax[1].set_xlabel("Pulse for low-significance bits (ns); others 24 ns")
    ax[1].set_ylabel("Write time and energy saved (%)")
    ax[1].set_title("(b) Saving on fp32 master + Adam m, v", fontsize=8)
    ax[1].legend(frameon=False, fontsize=6.5)
    ax[1].set_ylim(0, 100)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(RES, "fig_sigwrite.png"), dpi=220)
    fig.savefig(os.path.join(RES, "fig_sigwrite.pdf"))
    json.dump(share, open(os.path.join(RES, "low_bit_share.json"), "w"))
