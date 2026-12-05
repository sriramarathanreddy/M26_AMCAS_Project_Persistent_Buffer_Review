"""
Summarize sweep_results.csv: tables and plots of bit-level change vs model size, training phase
and checkpoint interval.

    python summarize_sweep.py                       # reads sweep_results.csv (+ _perbit.jsonl)
    python summarize_sweep.py --in other.csv --also quick.csv quick_1b.csv

Writes: summary_by_model.csv and four PNG figures.
"""
import argparse, csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = {"70m": 70_426_624, "160m": 162_322_944, "410m": 405_334_016, "1b": 1_011_781_632,
         "1.4b": 1_414_647_808, "2.8b": 2_775_208_960, "6.9b": 6_857_302_016, "12b": 11_846_072_320}


def load(paths):
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for r in csv.DictReader(f):
                if r.get("tensor_group") != "ALL":
                    continue
                size = r.get("size") or r["model"].split("pythia-")[-1].replace("-deduped", "")
                rows.append(dict(model=r["model"], size=size, params=SIZES.get(size, 0),
                                 s0=int(r["step_from"]), s1=int(r["step_to"]),
                                 flip=float(r["flip_frac"]), same=float(r["word_same"]),
                                 sign=float(r["sign_flip"]), exp=float(r["exp_flip"]), mant=float(r["mant_flip"]),
                                 xz=float(r["xor_zlib"]), rz=float(r["raw_zlib"])))
    uniq = {}
    for r in rows:
        uniq[(r["model"], r["s0"], r["s1"])] = r
    return sorted(uniq.values(), key=lambda r: (r["params"], r["s0"], r["s1"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="sweep_results.csv")
    ap.add_argument("--also", nargs="*", default=[], help="earlier result CSVs to merge (e.g. quick.csv)")
    a = ap.parse_args()
    rows = load([a.inp] + a.also)
    if not rows:
        raise SystemExit("no ALL rows found")

    # table
    with open("summary_by_model.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "params", "step_from", "step_to", "interval", "bits_changed_%", "unchanged_words_%",
                    "compare_then_write_saving_%", "xor_zlib_%", "raw_zlib_%"])
        for r in rows:
            w.writerow([r["model"], r["params"], r["s0"], r["s1"], r["s1"] - r["s0"], round(100 * r["flip"], 2),
                        round(100 * r["same"], 3), round(100 * (1 - r["flip"]), 1), round(100 * r["xz"], 1),
                        round(100 * r["rz"], 1)])
    print(f"{'model':30s} {'pair':>17s} {'bits chg':>9s} {'unch words':>11s} {'xor+zlib':>9s}")
    for r in rows:
        print(f"{r['model']:30s} {r['s0']:>7d}->{r['s1']:<8d} {100*r['flip']:8.2f}% {100*r['same']:10.3f}% {100*r['xz']:8.1f}%")

    # 1) vs model size at 70k -> 71k
    sel = [r for r in rows if (r["s0"], r["s1"]) == (70000, 71000)]
    if sel:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        ax.semilogx([r["params"] for r in sel], [100 * r["flip"] for r in sel], "o-", color="#4A6A8A")
        for r in sel:
            ax.annotate(r["size"], (r["params"], 100 * r["flip"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set_xlabel("Parameters"); ax.set_ylabel("Bits changed (%)"); ax.set_title("Steps 70,000 -> 71,000")
        fig.tight_layout(); fig.savefig("fig_vs_size.png", dpi=200)

    # 2) vs training phase (1000-step pairs)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for size in SIZES:
        pts = [r for r in rows if r["size"] == size and r["s1"] - r["s0"] == 1000]
        if len(pts) > 1:
            ax.plot([r["s0"] for r in pts], [100 * r["flip"] for r in pts], "o-", label=size)
    ax.set_xlabel("Training step"); ax.set_ylabel("Bits changed in 1,000 steps (%)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("fig_vs_phase.png", dpi=200)

    # 3) vs interval (pairs starting at 70k)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for size in SIZES:
        pts = [r for r in rows if r["size"] == size and r["s0"] == 70000]
        if len(pts) > 1:
            ax.plot([r["s1"] - r["s0"] for r in pts], [100 * r["flip"] for r in pts], "o-", label=size)
    ax.set_xscale("log"); ax.set_xlabel("Checkpoint interval (steps)"); ax.set_ylabel("Bits changed (%)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("fig_vs_interval.png", dpi=200)

    # 4) per-bit profile at 70k -> 71k
    pj = os.path.splitext(a.inp)[0] + "_perbit.jsonl"
    prof = {}
    if os.path.exists(pj):
        for line in open(pj):
            d = json.loads(line)
            if (d["step_from"], d["step_to"]) == (70000, 71000) and "F32" in d["per_bit"]:
                prof[d["size"]] = d["per_bit"]["F32"]
    if prof:
        fig, ax = plt.subplots(figsize=(6, 3))
        for size in SIZES:
            if size in prof:
                ax.plot(range(32), 100 * np.array(prof[size]), "o-", ms=2.5, label=size)
        ax.set_xlabel("Bit position (0 = mantissa LSB, 31 = sign)"); ax.set_ylabel("Bits changed (%)")
        ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("fig_perbit.png", dpi=200)
    print("wrote summary_by_model.csv and fig_*.png")


if __name__ == "__main__":
    main()
