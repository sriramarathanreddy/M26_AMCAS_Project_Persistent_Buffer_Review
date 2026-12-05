"""
Produce every number and figure used in the report.  Run from this directory:  python run_all.py
Outputs go to results/ (CSV) and figures/ (PNG).
"""
import os, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from params import *
from buffer_model import (c_required_burst, t_accept, t_durable_parallel, simulate_ring,
                          gc_rate_trace, reich_capacity)
from device_models import *

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def save(name, rows):
    with open(f"results/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n== {name}")
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# =============================================================================== 0. workload per node
rows = []
for m, w in WORKLOADS.items():
    nodes = max(1, w["procs"] // RANKS_PER_NODE)
    rows.append(dict(model=m, total_GB=w["size"] / GB, nodes=nodes, avg_node_GB=w["size"] / GB / nodes,
                     max_node_GB=w["per_node_max"] / GB, files=w["files"], files_per_rank=w["files"] / w["procs"],
                     t_shared_s=w["per_node_max"] / R_SHARED, t_local_s=w["per_node_max"] / R_SSD_LOCAL,
                     bw_for_60s_GBs=w["size"] / GB / 60))
save("workload_per_node", rows)

# =============================================================================== A1. capacity for zero stall
S = WORKLOADS["405B"]["per_node_max"]
rows = []
for r_in in (25, 50, 100, 200):
    for r_out_name, r_out in (("shared 7.6", R_SHARED), ("local 25", R_SSD_LOCAL)):
        rows.append(dict(r_in_GBs=r_in, sink=r_out_name, C_req_GB=c_required_burst(S, r_in * GB, r_out) / GB,
                         burst_s=S / (r_in * GB)))
save("A1_capacity_zero_stall", rows)

# =============================================================================== A2. accept time vs C (MRAM in the data path)
caps = np.array([0.5, 1, 2, 4, 8, 16, 32, 64, 94])
rows = []
for b_m in (10, 40, 100):
    for r_out_name, r_out in (("shared", R_SHARED), ("local", R_SSD_LOCAL)):
        for C in caps:
            rows.append(dict(b_mram_GBs=b_m, sink=r_out_name, C_GB=float(C),
                             t_accept_s=t_accept(S, C * GB, min(b_m * GB, R_D2H), r_out),
                             t_baseline_dram_async_s=S / R_D2H, t_ssd_only_s=S / r_out))
save("A2_accept_time_vs_capacity", rows)

# =============================================================================== A3. durability time, MRAM beside DRAM staging
rows = []
for b_m in (10, 40):
    for r_out_name, r_out in (("shared", R_SHARED), ("local", R_SSD_LOCAL)):
        for C in caps:
            td = t_durable_parallel(S, C * GB, b_m * GB, r_out)
            rows.append(dict(b_mram_GBs=b_m, sink=r_out_name, C_GB=float(C), t_durable_s=td,
                             t_durable_ssd_only_s=S / r_out + T_FSYNC_SSD * WORKLOADS["405B"]["files"] / 64,
                             saving_s=S / r_out - td))
save("A3_durability_time", rows)

# figure A: three architectures, 405B worst node, shared storage
fig, ax = plt.subplots(figsize=(7.2, 4.2))
r_out = R_SHARED
c = np.linspace(0.25, 94, 400)
ax.plot(c, [t_accept(S, x * GB, 40 * GB, r_out) for x in c], color="#555", lw=2,
        label="MRAM in data path (40 GB/s): GPU stall")
ax.plot(c, [t_durable_parallel(S, x * GB, 40 * GB, r_out) for x in c], color="#1f6fd1", lw=2.4,
        label="MRAM beside DRAM staging: time to durable")
ax.axhline(S / R_D2H, color="#999", ls="--", lw=1)
ax.text(60, S / R_D2H + 0.3, f"DCP async + pinned DRAM: GPU stall {S/R_D2H:.2f} s", fontsize=8, color="#555")
ax.axhline(S / r_out, color="#999", ls=":", lw=1)
ax.text(40, S / r_out + 0.3, f"SSD only: {S/r_out:.1f} s", fontsize=8, color="#555")
ax.set_xlabel("MRAM capacity per node (GB)")
ax.set_ylabel("seconds")
ax.set_title("405B, worst node (94 GB), shared storage 7.6 GB/s per node", fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/A_time_vs_capacity.png", dpi=160)

# =============================================================================== A4. ring-buffer simulation with GC dips
rows = []
T_sim = 60.0
dt = 1e-3
for p_enter in (0.0, 0.5, 2.0):
    trace = gc_rate_trace(R_SSD_LOCAL, T_sim, dt, p_enter=p_enter, mean_len=0.08, depth=0.2, seed=1)
    for C_GB in (0.25, 1, 4, 16):
        for chunk_MB in (16, 256):
            r = simulate_ring(S, C_GB * GB, chunk_MB * 1e6, r_in=R_D2H, b_mram=40 * GB,
                              r_out_trace=trace, dt=dt)
            rows.append(dict(gc_dips_per_s=p_enter, C_GB=C_GB, chunk_MB=chunk_MB, n_slots=r["n_slots"],
                             stall_s=r["stall_s"], t_accept_s=r["t_accept_s"], t_drain_s=r["t_drain_s"],
                             peak_GB=r["peak_GB"]))
save("A4_ring_sim", rows)

# Reich capacity needed purely to ride out GC dips when the producer is rate-matched to the SSD
rows = []
for p_enter in (0.5, 2.0, 5.0):
    tr = gc_rate_trace(R_SSD_LOCAL, 600, 1e-3, p_enter=p_enter, mean_len=0.08, depth=0.2, seed=2)
    for util in (0.8, 0.95):
        r_in = np.full_like(tr, util * R_SSD_LOCAL * (1 - 0.8 * p_enter * 0.08))
        rows.append(dict(gc_dips_per_s=p_enter, producer_util=util, reich_C_GB=reich_capacity(r_in, tr, 1e-3) / GB))
save("A5_reich_gc_jitter", rows)

# =============================================================================== A6. goodput (Young/Daly) per architecture
rows = []
for m in ("70B", "405B"):
    w = WORKLOADS[m]
    M = GPU_MTBF_S / w["procs"]                       # job MTBF
    S_node = w["per_node_max"]
    for arch, delta, t_dur in (
        ("sync to shared", S_node / R_SHARED, S_node / R_SHARED),
        ("DCP async, pinned DRAM", S_node / R_D2H, S_node / R_SHARED),
        ("async + 4 GB MRAM durability tier", S_node / R_D2H, t_durable_parallel(S_node, 4 * GB, 40 * GB, R_SHARED)),
        ("async + 94 GB MRAM (full shard)", S_node / R_D2H, t_durable_parallel(S_node, 94 * GB, 40 * GB, R_SHARED)),
    ):
        T_opt = math.sqrt(2 * delta * M)               # Young's interval
        # waste fraction: checkpoint stalls + expected rework (T/2 + exposure window) per failure
        waste_30 = delta / T_CKPT + (T_CKPT / 2 + t_dur) / M
        rows.append(dict(model=m, arch=arch, job_MTBF_h=M / 3600, stall_s=delta, t_durable_s=t_dur,
                         young_T_min=T_opt / 60, waste_pct_at_30min=100 * waste_30))
save("A6_goodput", rows)

# =============================================================================== B. write-path equations
rows = []
F45 = 0.002025  # um^2
# heavy metal from Seo & Roy Table I: 200 uOhm cm, 120 x 80 x 2 nm
r_hm = r_heavy_metal(200e-8, 80e-9, 120e-9, 2e-9)
for name, iw, tp, e_cell_pub, r_path, kind in (
    ("STT 1T-1MTJ (Seo & Roy)", 163e-6, 10e-9, 2.09e-12, 2500, "stt"),
    ("SOT conventional 2T (Seo & Roy)", 49e-6, 10e-9, 0.06e-12, r_hm, "sot"),
    ("SOT shared-BL (Seo & Roy)", 49e-6, 10e-9, 0.30e-12, r_hm, "sot"),
    ("SOT measured pMTJ (Zeng 2026)", 0.7e-3, 2e-9, 0.89e-12, None, "sot"),
):
    bw_100mA = current_limited_write_bw(100e-3, iw, tp, verify_s=0)
    bw_v = current_limited_write_bw(100e-3, iw, tp, verify_s=5e-9)
    rows.append(dict(cell=name, I_w_uA=iw * 1e6, t_p_ns=tp * 1e9, E_cell_pJ=e_cell_pub * 1e12,
                     R_write_path_ohm=r_path if r_path else float("nan"),
                     parallel_bits_100mA=int(100e-3 // iw), die_BW_GBs_100mA=bw_100mA / 8 / 1e9,
                     die_BW_GBs_with_verify=bw_v / 8 / 1e9,
                     J_per_GB_cell_only=e_cell_pub * 8e9))
save("B_write_path", rows)
print("R_HM (Seo&Roy) =", round(r_hm, 1), "ohm")

# =============================================================================== C1. endurance budget
rows = []
S_node = WORKLOADS["405B"]["per_node_max"]
for C_GB in (0.064, 0.5, 4, 16, 94):
    data = writes_per_cell(N_CKPT_LIFE, S_node, C_GB * GB)
    rows.append(dict(region="data ring", C_GB=C_GB, writes_per_cell_3y=data,
                     margin_vs_1e10=1e10 / data, margin_vs_1e12=1e12 / data))
# metadata hot spots: commit record per 1 MB chunk
for chunk in (1e6, 64e6):
    per_ckpt = S_node / chunk
    rows.append(dict(region=f"fixed head pointer, {int(chunk/1e6)} MB chunks", C_GB=0.0,
                     writes_per_cell_3y=N_CKPT_LIFE * per_ckpt,
                     margin_vs_1e10=1e10 / (N_CKPT_LIFE * per_ckpt), margin_vs_1e12=1e12 / (N_CKPT_LIFE * per_ckpt)))
    log_bytes = 64e6
    rows.append(dict(region=f"64 MB circular commit log, 64 B records, {int(chunk/1e6)} MB chunks", C_GB=0.064,
                     writes_per_cell_3y=N_CKPT_LIFE * per_ckpt * 64 / log_bytes,
                     margin_vs_1e10=1e10 / (N_CKPT_LIFE * per_ckpt * 64 / log_bytes),
                     margin_vs_1e12=1e12 / (N_CKPT_LIFE * per_ckpt * 64 / log_bytes)))
save("C1_endurance", rows)

# whole-cluster numbers for the user's scenario
total_life_PB = N_CKPT_LIFE * WORKLOADS["405B"]["size"] / 1e15
print(f"\nN_ckpt over 3 y = {N_CKPT_LIFE}; cluster bytes = {total_life_PB:.0f} PB")

# =============================================================================== C2. NAND endurance check (baseline the premise)
rows = []
for drives, tb, dwpd in ((8, 3.84, 1), (8, 3.84, 3), (4, 7.68, 1)):
    per_day = S_node * 48 / 1e12
    rows.append(dict(config=f"{drives} x {tb} TB, {dwpd} DWPD", node_TB_per_day=per_day,
                     rated_TB_per_day=drives * tb * dwpd, utilisation_pct=100 * per_day / (drives * tb * dwpd)))
save("C2_nand_dwpd", rows)

# =============================================================================== C3. retention / Delta
rows = []
for label, t in (("10 min", 600), ("1 day", 86400), ("1 week", 7 * 86400), ("10 years", 10 * 365 * 86400)):
    for bits_GB in (4, 94):
        d = delta_required(t, bits_GB * 1e9 * 8)
        rows.append(dict(window=label, buffer_GB=bits_GB, delta_at_85C=d, delta_300K_equiv=d * 358 / 300,
                         Ic_rel_to_10y=d / delta_required(10 * 365 * 86400, bits_GB * 1e9 * 8),
                         E_rel_to_10y=(d / delta_required(10 * 365 * 86400, bits_GB * 1e9 * 8)) ** 2))
save("C3_retention_delta", rows)

# figure C: lifetime writes per cell vs capacity, against endurance classes
fig, ax = plt.subplots(figsize=(7.2, 4.0))
cc = np.logspace(-3, 2.1, 200)
ax.loglog(cc, writes_per_cell(N_CKPT_LIFE, S_node, cc * GB), color="#1f6fd1", lw=2.4, label="data ring (perfect wear levelling)")
for y, lab in ((1e6, "eFlash-class eMRAM ~1e6"), (1e10, "standalone STT ~1e10"), (1e12, "SOT (Zeng 2026) >1e12")):
    ax.axhline(y, color="#999", lw=1, ls="--")
    ax.text(1.5e-3, y * 1.4, lab, fontsize=8, color="#555")
ax.axhline(N_CKPT_LIFE * S_node / 1e6, color="#c0392b", lw=1.2)
ax.text(1.5e-3, N_CKPT_LIFE * S_node / 1e6 / 4, "fixed commit pointer, 1 MB chunks", fontsize=8, color="#c0392b")
ax.set_xlabel("MRAM data-region capacity per node (GB)")
ax.set_ylabel("writes per cell over 3 years")
ax.set_title("405B every 30 min, 94 GB per node, 52,560 checkpoints", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig("figures/C_endurance.png", dpi=160)
print("\ndone")
