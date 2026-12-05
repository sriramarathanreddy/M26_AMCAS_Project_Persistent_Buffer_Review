"""Run NVSim for each MRAM cell x capacity x optimisation target; parse results into CSV."""
import subprocess, re, csv, os, sys, itertools
from cells import CELLS, cell_text
ROADMAP = os.environ.get('ROADMAP','LSTP')
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = """-DesignTarget: RAM
-OptimizationTarget: {opt}
-EnablePruning: Yes
-ProcessNode: {node}
-Capacity (MB): {cap}
-WordWidth (bit): 512
-DeviceRoadmap: {roadmap}
-LocalWireType: LocalAggressive
-LocalWireRepeaterType: RepeatedNone
-LocalWireUseLowSwing: No
-GlobalWireType: GlobalAggressive
-GlobalWireRepeaterType: RepeatedNone
-GlobalWireUseLowSwing: No
-Routing: H-tree
-InternalSensing: true
-MemoryCellInputFile: {cell}
-Temperature (K): 350
-BufferDesignOptimization: latency
"""
UNIT = {'ps':1e-3,'ns':1,'us':1e3,'ms':1e6, 'pJ':1e-3,'nJ':1,'uJ':1e3,'mJ':1e6,
        'uW':1e-3,'mW':1,'W':1e3, 'um^2':1e-6,'mm^2':1,
        'KB/s':1e-6,'MB/s':1e-3,'GB/s':1,'TB/s':1e3}
def num(s):
    m = re.match(r'\s*([-\d.eE+]+)\s*([A-Za-z^/0-9]+)', s)
    return float(m.group(1))*UNIT.get(m.group(2),float('nan')) if m else float('nan')
def grab(out, key):
    m = re.search(re.escape(key)+r'\s*=\s*([^\n]+)', out)
    return num(m.group(1)) if m else float('nan')
def run(name, cap, opt, node=45):
    cf = os.path.join(HERE, f'{name}.cell'); open(cf,'w').write(cell_text(CELLS[name]))
    cfg = os.path.join(HERE, f'run_{name}_{cap}_{opt}_{node}_{ROADMAP}.cfg')
    open(cfg,'w').write(CFG.format(opt=opt,node=node,cap=cap,cell=cf,roadmap=ROADMAP))
    out = subprocess.run([os.path.join(HERE,'nvsim'), cfg], capture_output=True, text=True, timeout=900).stdout
    open(cfg.replace('.cfg','.out'),'w').write(out)
    tot = out.split('Total Area')[0] if 'Total Area' in out else out
    area_m = re.search(r'Total Area\s*=\s*[^\n]*?=\s*([\d.eE+-]+\s*\S+)', out)
    return dict(cell=name, cap_MB=cap, opt=opt, node=node, roadmap=ROADMAP,
        area_mm2 = num(area_m.group(1)) if area_m else float('nan'),
        read_lat_ns = grab(out,'Read Latency'), write_lat_ns = grab(out,'Write Latency'),
        read_bw_GBs = grab(out,'Read Bandwidth'), write_bw_GBs = grab(out,'Write Bandwidth'),
        read_E_nJ = grab(out,'Read Dynamic Energy'), write_E_nJ = grab(out,'Write Dynamic Energy'),
        leak_mW = grab(out,'Leakage Power'))
if __name__ == '__main__':
    caps = [int(c) for c in (sys.argv[1].split(',') if len(sys.argv)>1 else ['128'])]
    opts = sys.argv[2].split(',') if len(sys.argv)>2 else ['WriteEDP']
    node = int(sys.argv[3]) if len(sys.argv)>3 else 45
    out = sys.argv[4] if len(sys.argv)>4 else os.path.join(HERE,'nvsim_results.csv')
    from multiprocessing import Pool
    jobs = list(itertools.product(CELLS, caps, opts, [node]))
    with Pool(min(len(jobs), os.cpu_count())) as p:
        rows = p.starmap(run, jobs)
    for r in rows: print(r)
    with open(out,'w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
