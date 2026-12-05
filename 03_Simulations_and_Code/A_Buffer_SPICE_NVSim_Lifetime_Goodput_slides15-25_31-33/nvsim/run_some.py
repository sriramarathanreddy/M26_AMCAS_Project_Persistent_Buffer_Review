import sys, csv, os
from multiprocessing import Pool
from run_nvsim import run
cells = sys.argv[1].split(','); cap = int(sys.argv[2]); opt = sys.argv[3]
with Pool(2) as p:
    rows = p.starmap(run, [(c, cap, opt, 45) for c in cells])
out = f'nvsim_{cap}MB_{opt}_part.csv'
new = not os.path.exists(out)
with open(out, 'a', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    if new: w.writeheader()
    w.writerows(rows)
for r in rows: print(r)
