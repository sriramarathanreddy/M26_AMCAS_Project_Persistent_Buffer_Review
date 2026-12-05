"""
Pythia checkpoint sweep: bit-level change between training checkpoints, across model sizes,
training phases and checkpoint intervals.

    pip install huggingface_hub safetensors numpy        (torch only needed for the .bin fallback)

    python pythia_sweep.py --dry-run                     # show the plan, download size and disk needed
    python pythia_sweep.py                               # default tier "medium": 70M .. 1.4B
    python pythia_sweep.py --tier large                  # adds 2.8B
    python pythia_sweep.py --tier all                    # adds 6.9B and 12B (very large downloads)
    python pythia_sweep.py --models 160m 410m            # only these sizes
    python pythia_sweep.py --skip-from quick.csv quick_1b.csv   # do not redo pairs already measured

The run is resumable: every finished pair is appended to the output CSV, and pairs already in it
(or in --skip-from files) are skipped. Downloads go to the Hugging Face cache and each revision is
deleted as soon as no remaining pair needs it, so disk use stays at about two checkpoints.

Outputs: sweep_results.csv (one row per model x pair x tensor group) and sweep_perbit.jsonl
(flip rate of each bit position per model x pair). Then run summarize_sweep.py.
"""
import argparse, csv, glob, json, os, shutil, sys, time, zlib
import numpy as np

SIZES = {  # parameters (from the Pythia model cards); fp32 checkpoint is about 4 bytes per parameter
    "70m": 70_426_624, "160m": 162_322_944, "410m": 405_334_016, "1b": 1_011_781_632,
    "1.4b": 1_414_647_808, "2.8b": 2_775_208_960, "6.9b": 6_857_302_016, "12b": 11_846_072_320,
}
TIERS = {
    "small": ["70m", "160m", "410m"],
    "medium": ["70m", "160m", "410m", "1b", "1.4b"],
    "large": ["70m", "160m", "410m", "1b", "1.4b", "2.8b"],
    "all": list(SIZES),
}
# Pythia publishes step0, log-spaced early steps, then every 1000 steps up to step143000.
PHASES = [(10000, 11000), (40000, 41000), (70000, 71000), (100000, 101000), (142000, 143000)]
INTERVALS = [(70000, 72000), (70000, 75000), (70000, 80000)]

LAYOUT = {"F16": (1, 5, 10), "BF16": (1, 8, 7), "F32": (1, 8, 23)}
UINT = {"F16": np.uint16, "BF16": np.uint16, "F32": np.uint32}
CHUNK = 1 << 24                                   # 16 M words per chunk keeps RAM near 1 GB


# ---------------------------------------------------------------------------------------- plan
def plan_pairs():
    """Ordered so that a downloaded revision is reused before it is deleted."""
    early = [p for p in PHASES if p[0] < 70000]
    mid = [(70000, 71000)] + [p for p in INTERVALS]
    late = [p for p in PHASES if p[0] > 70000]
    return early + mid + late


def repo(size, deduped):
    return f"EleutherAI/pythia-{size}{'-deduped' if deduped else ''}"


def ckpt_bytes(size):
    return SIZES[size] * 4


# ---------------------------------------------------------------------------------------- loading
def tensor_kind(name):
    low = name.lower()
    if "embed" in low or "wte" in low:
        return "embed"
    if "norm" in low or ".ln" in low:
        return "norm"
    if "attn" in low or "attention" in low:
        return "attn"
    if "mlp" in low or "ff_" in low:
        return "mlp"
    return "other"


class SafetensorsCkpt:
    """Lazy index of all tensors in a revision's *.safetensors files (no tensor data in RAM)."""
    def __init__(self, files):
        self.index = {}
        for path in files:
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if name == "__metadata__" or meta["dtype"] not in UINT:
                    continue
                a, b = meta["data_offsets"]
                self.index[name] = (meta["dtype"], path, 8 + n + a, b - a)

    def names(self):
        return self.index.keys()

    def info(self, name):
        dt, _, _, nbytes = self.index[name]
        return dt, nbytes

    def chunks(self, name):
        dt, path, off, nbytes = self.index[name]
        step = CHUNK * np.dtype(UINT[dt]).itemsize
        with open(path, "rb") as f:
            f.seek(off)
            done = 0
            while done < nbytes:
                k = min(step, nbytes - done)
                yield np.frombuffer(f.read(k), dtype=UINT[dt])
                done += k


class TorchBinCkpt:
    """Fallback for revisions that only ship pytorch_model*.bin (needs torch >= 2.1 for mmap)."""
    TMAP = None

    def __init__(self, files):
        import torch
        TorchBinCkpt.TMAP = {torch.float32: ("F32", torch.int32), torch.float16: ("F16", torch.int16),
                             torch.bfloat16: ("BF16", torch.int16)}
        self.t = {}
        for path in files:
            sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            for k, v in sd.items():
                if hasattr(v, "dtype") and v.dtype in self.TMAP:
                    self.t[k] = v

    def names(self):
        return self.t.keys()

    def info(self, name):
        v = self.t[name]
        return self.TMAP[v.dtype][0], v.numel() * v.element_size()

    def chunks(self, name):
        v = self.t[name]
        dt, it = self.TMAP[v.dtype]
        flat = v.contiguous().view(-1).view(it)
        for i in range(0, flat.numel(), CHUNK):
            yield flat[i:i + CHUNK].numpy().view(UINT[dt])


def open_revision(model, rev, local=None, cache=None):
    """Return (checkpoint, snapshot_dir). Downloads only weight files."""
    if local:
        root = os.path.join(local, rev)
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download(model, revision=rev, cache_dir=cache,
                                 allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"])
        if not glob.glob(os.path.join(root, "*.safetensors")):
            root = snapshot_download(model, revision=rev, cache_dir=cache,
                                     allow_patterns=["*.bin", "*.bin.index.json", "config.json"])
    st = sorted(glob.glob(os.path.join(root, "*.safetensors")))
    if st:
        return SafetensorsCkpt(st), root
    bins = sorted(glob.glob(os.path.join(root, "*.bin")))
    if bins:
        return TorchBinCkpt(bins), root
    raise FileNotFoundError(f"no weight files for {model}@{rev}")


# ---------------------------------------------------------------------------------------- comparison
def compare_pair(A, B):
    """Streamed bit comparison of two checkpoints; returns per-group rows and per-bit flip rates."""
    groups = {}
    perbit = {}
    for name in sorted(set(A.names()) & set(B.names())):
        dta, na = A.info(name)
        dtb, nb_ = B.info(name)
        if dta != dtb or na != nb_ or na == 0:
            continue
        s_, e_, m_ = LAYOUT[dta]
        nb = s_ + e_ + m_
        flips = np.zeros(nb, dtype=np.int64)
        same = words = 0
        cx, cr = zlib.compressobj(6), zlib.compressobj(6)
        zx = zr = 0
        for a, b in zip(A.chunks(name), B.chunks(name)):
            x = np.bitwise_xor(a, b)
            for bit in range(nb):
                flips[bit] += int(np.count_nonzero((x >> bit) & 1))
            same += int(np.count_nonzero(x == 0))
            words += x.size
            zx += len(cx.compress(x.tobytes()))
            zr += len(cr.compress(b.tobytes()))
        zx += len(cx.flush())
        zr += len(cr.flush())
        for key in ((dta, tensor_kind(name)), (dta, "ALL")):
            g = groups.setdefault(key, dict(flips=np.zeros(nb, dtype=np.int64), same=0, words=0, zx=0, zr=0, layout=(s_, e_, m_)))
            g["flips"] += flips
            g["same"] += same
            g["words"] += words
            g["zx"] += zx
            g["zr"] += zr
    rows = []
    for (dt, kind), g in sorted(groups.items()):
        s_, e_, m_ = g["layout"]
        pb = g["flips"] / max(g["words"], 1)
        nbytes = g["words"] * (s_ + e_ + m_) // 8
        rows.append(dict(dtype=dt, tensor_group=kind, bytes=nbytes,
                         flip_frac=round(float(pb.mean()), 6),
                         word_same=round(g["same"] / max(g["words"], 1), 6),
                         sign_flip=round(float(pb[m_ + e_:].mean()), 6),
                         exp_flip=round(float(pb[m_:m_ + e_].mean()), 6),
                         mant_flip=round(float(pb[:m_].mean()), 6),
                         dead_low_bits=int(np.argmax(pb > 0)) if (pb > 0).any() else s_ + e_ + m_,
                         xor_zlib=round(g["zx"] / max(nbytes, 1), 5),
                         raw_zlib=round(g["zr"] / max(nbytes, 1), 5)))
        if kind == "ALL":
            perbit[dt] = [round(float(v), 6) for v in pb]
    return rows, perbit


# ---------------------------------------------------------------------------------------- cache cleanup
def delete_unneeded(model, keep_revs, cache):
    """Delete cached revisions of `model` that no remaining pair needs."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return 0
    info = scan_cache_dir(cache) if cache else scan_cache_dir()
    hashes = []
    for r in info.repos:
        if r.repo_id != model:
            continue
        for rev in r.revisions:
            if rev.refs and not (set(rev.refs) & keep_revs):
                hashes.append(rev.commit_hash)
    if hashes:
        strategy = info.delete_revisions(*hashes)
        strategy.execute()
        return strategy.expected_freed_size
    return 0


# ---------------------------------------------------------------------------------------- driver
FIELDS = ["model", "size", "params", "step_from", "step_to", "interval", "dtype", "tensor_group", "bytes",
          "flip_frac", "word_same", "sign_flip", "exp_flip", "mant_flip", "dead_low_bits", "xor_zlib", "raw_zlib"]


def done_pairs(paths):
    done = set()
    for p in paths:
        if os.path.exists(p):
            with open(p) as f:
                for r in csv.DictReader(f):
                    done.add((r["model"], int(r["step_from"]), int(r["step_to"])))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS), default="medium")
    ap.add_argument("--models", nargs="+", choices=list(SIZES), help="override the tier with these sizes")
    ap.add_argument("--deduped", action="store_true", help="use the pythia-*-deduped models")
    ap.add_argument("--out", default="sweep_results.csv")
    ap.add_argument("--skip-from", nargs="*", default=[], help="CSV files whose pairs are already measured")
    ap.add_argument("--cache", help="Hugging Face cache directory (default: HF_HOME / ~/.cache/huggingface)")
    ap.add_argument("--keep", action="store_true", help="keep downloads instead of deleting them")
    ap.add_argument("--local", help="offline test: folder with <revision>/*.safetensors")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    sizes = a.models or TIERS[a.tier]
    pairs = plan_pairs()
    done = done_pairs([a.out] + a.skip_from)
    todo = [(s, p) for s in sizes for p in pairs if (repo(s, a.deduped), *p) not in done]

    # download estimate: revisions per model, counted once each (they are reused across pairs)
    total_dl = 0
    for s in sizes:
        revs = {r for p in pairs if (repo(s, a.deduped), *p) not in done for r in p}
        total_dl += len(revs) * ckpt_bytes(s)
    peak = max((2 * ckpt_bytes(s) for s in sizes), default=0)
    free = shutil.disk_usage(a.cache or os.path.expanduser("~")).free
    print(f"models: {', '.join(sizes)}{' (deduped)' if a.deduped else ''}")
    print(f"pairs to run: {len(todo)} (skipping {len(sizes) * len(pairs) - len(todo)} already done)")
    print(f"total download ~{total_dl / 1e9:.0f} GB; peak disk ~{peak / 1e9:.1f} GB (free: {free / 1e9:.0f} GB)")
    for s, p in todo:
        print(f"  {repo(s, a.deduped):32s} step{p[0]} -> step{p[1]}  ({ckpt_bytes(s) / 1e9:.1f} GB per checkpoint)")
    if a.dry_run or not todo:
        return
    if peak * 1.1 > free and not a.local:
        print(f"WARNING: free disk {free / 1e9:.0f} GB may not hold two checkpoints of the largest model.")

    new_file = not os.path.exists(a.out)
    perbit_path = os.path.splitext(a.out)[0] + "_perbit.jsonl"
    with open(a.out, "a", newline="") as fcsv, open(perbit_path, "a") as fjs:
        w = csv.DictWriter(fcsv, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for s in sizes:
            model = repo(s, a.deduped)
            mine = [p for p in pairs if (model, *p) not in done]
            for i, (s0, s1) in enumerate(mine):
                t0 = time.time()
                try:
                    A, _ = open_revision(model, f"step{s0}", a.local, a.cache)
                    B, _ = open_revision(model, f"step{s1}", a.local, a.cache)
                    rows, perbit = compare_pair(A, B)
                except Exception as ex:                       # keep going with the next pair
                    print(f"  FAILED {model} {s0}->{s1}: {type(ex).__name__}: {ex}", flush=True)
                    continue
                for r in rows:
                    w.writerow(dict(model=model, size=s, params=SIZES[s], step_from=s0, step_to=s1,
                                    interval=s1 - s0, **r))
                fcsv.flush()
                fjs.write(json.dumps(dict(model=model, size=s, step_from=s0, step_to=s1, per_bit=perbit)) + "\n")
                fjs.flush()
                allr = next((r for r in rows if r["tensor_group"] == "ALL"), None)
                if allr:
                    print(f"  {model} {s0}->{s1}: bits changed {allr['flip_frac']:.4f}, unchanged words "
                          f"{allr['word_same']:.4f}, dead low bits {allr['dead_low_bits']} "
                          f"[{time.time() - t0:.0f} s]", flush=True)
                del A, B
                if not a.keep and not a.local:
                    keep = {f"step{r}" for p in mine[i + 1:] for r in p}
                    freed = delete_unneeded(model, keep, a.cache)
                    if freed:
                        print(f"    freed {freed / 1e9:.1f} GB", flush=True)
    print(f"done -> {a.out}, {perbit_path}")


if __name__ == "__main__":
    main()
