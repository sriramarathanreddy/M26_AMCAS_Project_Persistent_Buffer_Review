"""
Part C - how many bits actually change between consecutive checkpoints of LLM-style training state?

Trains a small MLP with AdamW (LLM-like hyper-parameters: init std 0.02, lr 3e-4, betas (0.9, 0.95),
weight decay 0.1) on a noisy teacher task in pure numpy, keeps fp32 master weights, Adam m and v,
and a bf16 copy of the weights - the same four tensors a DCP checkpoint holds.  Every K steps it
compares the snapshot with the previous one and reports, per tensor class:

  flip_frac     fraction of bits that differ  -> energy saved by data-comparison write (DCW / compare-then-write)
  word_same     fraction of 16/32-bit words that are identical -> what word-level differential checkpointing skips
  xor_zlib      compressed size of the XOR delta / raw size -> what a compressing differential checkpoint stores
  raw_zlib      compressed size of the raw snapshot / raw size

Run:  python bitflip_experiment.py  [steps]      (writes results/bitflip.csv)
"""
import numpy as np, zlib, csv, os, sys

rng = np.random.default_rng(0)
D_IN, D_H, D_OUT, BATCH = 256, 1024, 256, 64
LR, B1, B2, EPS, WD = 3e-4, 0.9, 0.95, 1e-8, 0.1


def bf16(x):
    """Round-to-nearest-even fp32 -> bf16, returned as uint16 bit pattern."""
    u = x.astype(np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def popcount(a):
    a = a.view(np.uint8)
    return int(np.unpackbits(a).sum())


def stats(prev, cur):
    x = np.bitwise_xor(prev, cur)
    nbits = x.nbytes * 8
    return dict(flip_frac=popcount(x) / nbits,
                word_same=float(np.mean(x == 0)),
                xor_zlib=len(zlib.compress(x.tobytes(), 6)) / x.nbytes,
                raw_zlib=len(zlib.compress(cur.tobytes(), 6)) / cur.nbytes)


def main(total_steps=3000, intervals=(1, 10, 100, 1000)):
    W1 = (rng.standard_normal((D_IN, D_H)) * 0.02).astype(np.float32)
    W2 = (rng.standard_normal((D_H, D_OUT)) * 0.02).astype(np.float32)
    T1 = rng.standard_normal((D_IN, D_H)).astype(np.float32) / np.sqrt(D_IN)
    T2 = rng.standard_normal((D_H, D_OUT)).astype(np.float32) / np.sqrt(D_H)
    params = [W1, W2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    snaps = {K: None for K in intervals}
    acc = {K: {c: [] for c in ("bf16_weights", "fp32_master", "adam_m", "adam_v")} for K in intervals}

    def snapshot():
        return {"bf16_weights": np.concatenate([bf16(p).ravel() for p in params]),
                "fp32_master": np.concatenate([p.ravel() for p in params]).view(np.uint32).copy(),
                "adam_m": np.concatenate([x.ravel() for x in m]).view(np.uint32).copy(),
                "adam_v": np.concatenate([x.ravel() for x in v]).view(np.uint32).copy()}

    for step in range(1, total_steps + 1):
        X = rng.standard_normal((BATCH, D_IN)).astype(np.float32)
        Y = np.maximum(X @ T1, 0) @ T2 + 0.1 * rng.standard_normal((BATCH, D_OUT)).astype(np.float32)
        H = np.maximum(X @ params[0], 0)
        P = H @ params[1]
        G = (P - Y) / BATCH
        g2 = H.T @ G
        g1 = X.T @ ((G @ params[1].T) * (H > 0))
        for i, g in enumerate((g1, g2)):
            m[i] = B1 * m[i] + (1 - B1) * g
            v[i] = B2 * v[i] + (1 - B2) * g * g
            mh = m[i] / (1 - B1 ** step)
            vh = v[i] / (1 - B2 ** step)
            params[i] -= LR * (mh / (np.sqrt(vh) + EPS) + WD * params[i])
        for K in intervals:
            if step % K == 0 and step > 200:          # skip the warm-up transient
                s = snapshot()
                if snaps[K] is not None:
                    for c in s:
                        acc[K][c].append(stats(snaps[K][c], s[c]))
                snaps[K] = s
    rows = []
    for K in intervals:
        for c, lst in acc[K].items():
            if not lst:
                continue
            rows.append(dict(interval_steps=K, tensor=c, n=len(lst),
                             **{k: round(float(np.mean([d[k] for d in lst])), 4) for k in lst[0]}))
    os.makedirs("results", exist_ok=True)
    with open("results/bitflip.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    return rows


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
