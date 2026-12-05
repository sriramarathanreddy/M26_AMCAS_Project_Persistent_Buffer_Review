
import sys, os, json, subprocess
from concurrent.futures import ThreadPoolExecutor
TR = "/root/ram/work/traces"; os.makedirs(TR, exist_ok=True)
BG, BK, COLS = 4, 4, 128
def make_trace(name, n_lines, mapping, short_frac=0.0, short_row_min=1 << 15, plane_chunk=1024):
    path = f"{TR}/{name}.trace"
    if os.path.exists(path): return path
    nb = BG * BK; cnt = {False: 0, True: 0}
    period = int(round(plane_chunk / (1 - short_frac))) if 0 < short_frac < 1 else plane_chunk
    nlong = int(round(period * (1 - short_frac)))
    with open(path, "w") as f:
        for i in range(n_lines):
            is_s = short_frac >= 1 or (short_frac > 0 and (i % period) >= nlong)
            j = cnt[is_s]; cnt[is_s] += 1
            if mapping == "row":
                col = j % COLS; b = (j // COLS) % nb; row = j // (COLS * nb)
            else:
                b = j % nb; col = (j // nb) % COLS; row = j // (nb * COLS)
            if is_s: row += short_row_min
            f.write(f"W 0,0,{b % BG},{b // BG},{row},{col*8}\n")
    return path
def sim(cfg):
    env = dict(os.environ, STT_SHORT_ROW_MIN=str(1 << 15) if cfg.get("short") else "-1")
    p = subprocess.run([sys.executable, "/root/ram/work/rsim.py", json.dumps(cfg)], capture_output=True, text=True, env=env)
    line = [l for l in p.stdout.splitlines() if l.startswith("JSON")]
    if not line: raise RuntimeError(p.stderr[-2000:])
    out = json.loads(line[0][4:]); out["cfg"] = cfg; return out
def sims(cfgs, workers=2):
    with ThreadPoolExecutor(workers) as ex: return list(ex.map(sim, cfgs))
