"""
Bit-level change between consecutive *real* LLM training checkpoints (Pythia / OLMo on Hugging Face).

For each pair of consecutive revisions (e.g. step100000 -> step101000) it downloads only the weight
files (*.safetensors), compares every tensor bit-for-bit WITHOUT any dtype conversion, and reports:

  flip_frac        fraction of bits that differ                  -> compare-then-write savings = 1 - flip_frac
  word_same        fraction of words (fp16/bf16/fp32) unchanged   -> word-level differential checkpoint savings
  xor_zlib         zlib size of the XOR delta / raw size          -> compressed differential checkpoint size
  sign/exp/mant    flip rate per field (sign, exponent, mantissa) -> where the flips are (wear by bit position)
  per_bit          flip rate of each bit position 0..15/31        -> input for bit-rotation wear levelling

Usage (needs:  pip install huggingface_hub safetensors numpy):
  python measure_real_checkpoints.py --model EleutherAI/pythia-160m --steps 1000 2000 10000 11000 \
      70000 71000 142000 143000 --out results_pythia160m.csv
  python measure_real_checkpoints.py --plan pythia          # runs the recommended plan (see PLANS)

Pairs are formed from consecutive entries of --steps: (s0,s1), (s2,s3), ... so you choose the interval.
Memory use is bounded (tensors are streamed in chunks), so 1B+ models run on a laptop.
Downloads are cached by huggingface_hub (~/.cache/huggingface); --clean deletes each revision after use.
Add --local DIR to read revisions from local folders DIR/<revision>/*.safetensors instead (offline test).
"""
import argparse, csv, os, sys, zlib, shutil, time, json, glob
import numpy as np

# Pythia: 154 checkpoints, step0..step143000 every 1000 steps (plus early log-spaced). Batch = 2M tokens/step.
PLANS = {
    "pythia": [
        ("EleutherAI/pythia-70m", [1000, 2000, 10000, 11000, 40000, 41000, 70000, 71000, 100000, 101000, 142000, 143000]),
        ("EleutherAI/pythia-160m", [1000, 2000, 10000, 11000, 70000, 71000, 142000, 143000]),
        ("EleutherAI/pythia-410m", [10000, 11000, 70000, 71000, 142000, 143000]),
        ("EleutherAI/pythia-1b", [10000, 11000, 70000, 71000, 142000, 143000]),
        # interval sweep at one point in training: 1k, 2k, 5k, 10k steps apart
        ("EleutherAI/pythia-160m", [70000, 72000, 70000, 75000, 70000, 80000]),
    ],
}

LAYOUT = {"F16": (1, 5, 10), "BF16": (1, 8, 7), "F32": (1, 8, 23)}
UINT = {"F16": np.uint16, "BF16": np.uint16, "F32": np.uint32}


def revision_name(model, step):
    return f"step{step}"


def index_safetensors(path):
    """Return {name: (dtype_str, path, absolute_offset, nbytes)} without reading tensor data."""
    out = {}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    base = 8 + n
    for name, meta in header.items():
        if name == "__metadata__" or meta["dtype"] not in UINT:
            continue
        a, b = meta["data_offsets"]
        out[name] = (meta["dtype"], path, base + a, b - a)
    return out


def read_chunks(entry, chunk_words=1 << 24):
    """Yield a tensor's raw words in chunks (16 M words at a time) so memory stays bounded."""
    dt, path, off, nbytes = entry
    word = np.dtype(UINT[dt]).itemsize
    step = chunk_words * word
    with open(path, "rb") as f:
        f.seek(off)
        done = 0
        while done < nbytes:
            k = min(step, nbytes - done)
            yield np.frombuffer(f.read(k), dtype=UINT[dt])
            done += k


def load_revision(model, rev, local=None, cache=None):
    if local:
        files = sorted(glob.glob(os.path.join(local, rev, "*.safetensors")))
        path_root = os.path.join(local, rev)
    else:
        from huggingface_hub import snapshot_download
        path_root = snapshot_download(model, revision=rev, allow_patterns=["*.safetensors", "config.json"],
                                      cache_dir=cache)
        files = sorted(glob.glob(os.path.join(path_root, "*.safetensors")))
    if not files:
        raise SystemExit(f"No .safetensors files for {model}@{rev}. Older Pythia revisions may only have "
                         f"pytorch_model.bin; see README for the .bin fallback.")
    tensors = {}
    for p in files:
        tensors.update(index_safetensors(p))
    return tensors, path_root


def bit_stats(entry_a, entry_b, dt):
    """Streamed comparison of two tensors: per-bit flip counts, unchanged words, zlib sizes."""
    s, e, m = LAYOUT[dt]
    nb = s + e + m
    flips = np.zeros(nb, dtype=np.int64)
    same = words = 0
    cx, cr = zlib.compressobj(6), zlib.compressobj(6)
    zx = zr = 0
    for a, b in zip(read_chunks(entry_a), read_chunks(entry_b)):
        x = np.bitwise_xor(a, b)
        for bit in range(nb):
            flips[bit] += int(np.count_nonzero((x >> bit) & 1))
        same += int(np.count_nonzero(x == 0))
        words += x.size
        zx += len(cx.compress(x.tobytes()))
        zr += len(cr.compress(b.tobytes()))
    zx += len(cx.flush())
    zr += len(cr.flush())
    per_bit = flips / max(words, 1)
    nbytes = words * (nb // 8)
    return dict(flip_frac=float(per_bit.mean()), word_same=same / max(words, 1),
                sign_flip=float(per_bit[m + e:].mean()), exp_flip=float(per_bit[m:m + e].mean()),
                mant_flip=float(per_bit[:m].mean()),
                xor_zlib=zx / nbytes, raw_zlib=zr / nbytes), per_bit


def compare(model, s0, s1, local=None, cache=None, clean=False):
    A, pa = load_revision(model, revision_name(model, s0), local, cache)
    B, pb = load_revision(model, revision_name(model, s1), local, cache)
    rows, perbit_acc, total = [], {}, {}
    agg = {}
    for name in sorted(set(A) & set(B)):
        ea, eb = A[name], B[name]
        dta, dtb = ea[0], eb[0]
        if dta != dtb or ea[3] != eb[3] or ea[3] == 0:
            continue
        st, pbit = bit_stats(ea, eb, dta)
        low = name.lower()
        kind = ("embed" if ("embed" in low or "wte" in low or "embed_out" in low) else
                "norm" if ("norm" in low or ".ln" in low) else
                "attn" if ("attn" in low or "attention" in low) else
                "mlp" if ("mlp" in low or "ff_" in low) else "other")
        w = ea[3]
        for k, v in st.items():
            agg.setdefault((dta, kind, k), [0.0, 0])
            agg[(dta, kind, k)][0] += v * w
            agg[(dta, kind, k)][1] += w
            agg.setdefault((dta, "ALL", k), [0.0, 0])
            agg[(dta, "ALL", k)][0] += v * w
            agg[(dta, "ALL", k)][1] += w
        perbit_acc.setdefault(dta, np.zeros_like(pbit))
        perbit_acc[dta] += pbit * w
        total[dta] = total.get(dta, 0) + w
    kinds = sorted({(d, k) for d, k, _ in agg})
    for d, k in kinds:
        r = dict(model=model, step_from=s0, step_to=s1, interval=s1 - s0, dtype=d, tensor_group=k,
                 bytes=agg[(d, k, "flip_frac")][1])
        for m in ("flip_frac", "word_same", "sign_flip", "exp_flip", "mant_flip", "xor_zlib", "raw_zlib"):
            r[m] = round(agg[(d, k, m)][0] / agg[(d, k, m)][1], 5)
        rows.append(r)
    perbit = {d: (perbit_acc[d] / total[d]).round(5).tolist() for d in perbit_acc}
    if clean and not local:
        for p in (pa, pb):
            shutil.rmtree(p, ignore_errors=True)
    return rows, perbit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--steps", type=int, nargs="+")
    ap.add_argument("--plan", choices=list(PLANS))
    ap.add_argument("--out", default="results_real_checkpoints.csv")
    ap.add_argument("--local", help="offline: folder with <revision>/*.safetensors")
    ap.add_argument("--cache", help="huggingface cache dir")
    ap.add_argument("--clean", action="store_true", help="delete downloaded revisions after each pair")
    a = ap.parse_args()
    jobs = PLANS[a.plan] if a.plan else [(a.model, a.steps)]
    rows, perbits = [], []
    for model, steps in jobs:
        if len(steps) % 2:
            sys.exit("--steps needs an even number of entries (pairs)")
        for i in range(0, len(steps), 2):
            t = time.time()
            r, pb = compare(model, steps[i], steps[i + 1], a.local, a.cache, a.clean)
            rows += r
            perbits.append(dict(model=model, step_from=steps[i], step_to=steps[i + 1], per_bit=pb))
            allrow = [x for x in r if x["tensor_group"] == "ALL"]
            for x in allrow:
                print(f"{model} {steps[i]}->{steps[i+1]} {x['dtype']}: flip {x['flip_frac']:.3f} "
                      f"same {x['word_same']:.4f} xor_zlib {x['xor_zlib']:.3f} "
                      f"(sign {x['sign_flip']:.4f} exp {x['exp_flip']:.4f} mant {x['mant_flip']:.3f}) "
                      f"[{time.time()-t:.0f}s]", flush=True)
            with open(a.out, "w", newline="") as f:          # write as we go
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            with open(a.out.replace(".csv", "_perbit.json"), "w") as f:
                json.dump(perbits, f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
