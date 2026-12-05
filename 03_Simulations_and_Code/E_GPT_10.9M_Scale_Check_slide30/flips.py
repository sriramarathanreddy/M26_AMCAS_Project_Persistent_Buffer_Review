"""
Bit-level write statistics of the complete training state of the small GPT (snaps/ref_*.npz).

1. per-tensor flip fraction (bf16 weights, fp32 master, Adam m, Adam v) vs interval and training phase
2. per-bit-position flip probability of the fp32 tensors
3. compare-then-write saving vs MRAM ring capacity: the checkpoint stream [bf16|master|m|v] of successive
   checkpoints is written into a ring of C bytes; byte p overwrites byte p - C. C = S is the home-location
   layout (each word overwrites its own previous version); C < S overwrites unrelated data.
"""
import os, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SN = os.path.join(HERE, "snaps")
RES = os.path.join(HERE, "res")
POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int64)


def load(step):
    z = np.load(os.path.join(SN, f"ref_{step:05d}.npz"))
    return dict(bf16=z["bf16"].view(np.uint16), master=z["master"].view(np.uint32),
                m=z["m"].view(np.uint32), v=z["v"].view(np.uint32))


def flip_frac(a, b):
    x = (a ^ b).view(np.uint8)
    return POP[x].sum() / (8 * x.size)


def per_bit(a, b, nbits=32):
    x = a ^ b
    return [float(((x >> k) & 1).mean()) for k in range(nbits)]


def stream(d):
    return np.concatenate([d["bf16"].view(np.uint8), d["master"].view(np.uint8), d["m"].view(np.uint8), d["v"].view(np.uint8)])


if __name__ == "__main__":
    out = {}
    # 1 -------------------------------------------------------------- interval x phase
    rows = []
    PAIRS = {1000: (100,), 1800: (100,), 2000: (50, 100, 200, 500, 1000), 2900: (100,)}
    for start, dts in PAIRS.items():
        a = load(start)
        for dt in dts:
            b = load(start + dt)
            r = dict(start=start, interval=dt)
            for k in ("bf16", "master", "m", "v"):
                r[k] = round(float(flip_frac(a[k], b[k])), 4)
                r[k + "_same_words"] = round(float((a[k] == b[k]).mean()), 4)
            nb = {k: a[k].nbytes for k in a}
            r["byte_weighted"] = round(sum(r[k] * nb[k] for k in nb) / sum(nb.values()), 4)
            rows.append(r)
            print(r, flush=True)
    out["interval_phase"] = rows
    # 2 -------------------------------------------------------------- per-bit
    a, b = load(2000), load(2100)
    out["per_bit_2000_2100"] = {k: per_bit(a[k], b[k]) for k in ("master", "m", "v")}
    out["per_bit_2000_2100"]["bf16"] = per_bit(a["bf16"], b["bf16"], 16)
    # 3 -------------------------------------------------------------- ring capacity
    s0, s1, s2 = stream(load(1800)), stream(load(1900)), stream(load(2000))
    S = s2.size
    hist = np.concatenate([s0, s1])          # what the ring held before checkpoint 2000 is written
    full = np.concatenate([hist, s2])
    base = hist.size
    ring = []
    for frac in (1 / 128, 1 / 32, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0, 1.5, 2.0):
        C = int(round(frac * S))
        old = full[base - C: base - C + S]
        f = POP[(old ^ s2)].sum() / (8 * S)
        ring.append(dict(C_over_S=frac, bits_flipped=round(float(f), 4), ctw_saving=round(float(1 - f), 4)))
        print(ring[-1], flush=True)
    out["ring"] = ring
    out["S_bytes"] = int(S)
    json.dump(out, open(os.path.join(RES, "flips.json"), "w"), indent=1)
