"""Fig. C: 10.9 M-parameter GPT vs 1.9 M: per-bit change and resume after significance-aware writes."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R1, R2 = "/root/gptckpt/res/", "/root/gpt11m/res/"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"master": "#4C72B0", "m": "#7FAE8A", "v": "#B07A7A"}
small = json.load(open(R1 + "flips.json"))["per_bit_2000_2100"]
big = json.load(open(R2 + "flips.json"))["per_bit_2000_2100"]

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
for k, lab in (("master", "fp32 master"), ("m", "Adam m"), ("v", "Adam v")):
    ax[0].plot(range(32), np.array(big[k]) * 100, color=COL[k], lw=1.2, label=f"{lab}, 10.9 M")
    ax[0].plot(range(32), np.array(small[k]) * 100, color=COL[k], lw=0.9, ls=":", label=f"{lab}, 1.9 M")
ax[0].axvspan(-0.5, 15.5, color="#4C72B0", alpha=0.07)
ax[0].set_xlim(-0.5, 31.5); ax[0].set_ylim(0, 62)
ax[0].set_xlabel("Bit position (0 = LSB, 31 = sign)"); ax[0].set_ylabel("Bits changed (%)")
ax[0].set_title("(a) Per-bit change, steps 2000→2100", fontsize=8)
ax[0].legend(frameon=False, fontsize=5.8, ncol=2, loc="lower left")

base = {x["step"]: x["val"] for x in json.load(open(R2 + "sig_exact.json"))["log"]}
lab = {"noise_seed1": "exact, other data order", "k16_10ns": "k=16, 10 ns", "k16_skip": "k=16, not written",
       "k23_skip": "k=23, not written"}
sty = {"noise_seed1": dict(color="#999999", ls="--"), "k16_10ns": dict(color="#4C72B0"), "k16_skip": dict(color="#2B4C7E", ls="-."),
       "k23_skip": dict(color="#C06A2B")}
summ = {}
for n in lab:
    f = R2 + f"sig_{n}.json"
    if not os.path.exists(f):
        continue
    L = json.load(open(f))["log"]
    dv = [x["val"] - base[x["step"]] for x in L]
    summ[n] = dict(d_restore=dv[0], d_end=dv[-1], max_abs=max(abs(x) for x in dv), max_abs_after100=max(abs(x) for x in dv[1:]))
    ax[1].plot([x["step"] for x in L], dv, marker="o", ms=2, lw=1, label=lab[n], **sty[n])
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("Training step after restore at 2000")
ax[1].set_ylabel("Δ validation loss vs. exact\nrestore (nats/byte)")
ax[1].set_title("(b) Resume, 10.9 M model", fontsize=8)
ax[1].legend(frameon=False, fontsize=6.3, loc="upper right")
fig.tight_layout(pad=0.4)
fig.savefig(R2 + "fig_scale.png", dpi=220)
fig.savefig(R2 + "fig_scale.pdf")
json.dump(summ, open(R2 + "sig_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
