"""
Workload and system parameters, each with its source.  Units: bytes, seconds, GB = 1e9 B, GiB = 2**30 B.

Change values here; every model and figure reads from this file.
"""
GiB = 2**30
GB = 1e9

# ---------------------------------------------------------------------------------------------
# MLPerf Storage v3.0 checkpointing workloads (mlcommons.org/benchmarks/storage, and
# github.com/mlcommons/storage Submission_guidelines.md Table 2 + cache-clearing table).
#   size        : total checkpoint written per checkpoint event
#   procs       : TP x PP x DP ranks (one rank = one emulated accelerator)
#   files       : files per checkpoint
#   per_node_max: bytes the most-loaded 8-rank node writes (the "Subset: 8-process size" row)
# ---------------------------------------------------------------------------------------------
WORKLOADS = {
    "8B":   dict(size=105 * GiB,  procs=8,   tp=1, pp=1,  dp=8, zero=3, files=16,   per_node_max=105 * GB),
    "70B":  dict(size=911 * GiB,  procs=64,  tp=8, pp=1,  dp=8, zero=3, files=128,  per_node_max=114 * GB),
    "405B": dict(size=5290 * GiB, procs=512, tp=8, pp=32, dp=2, zero=1, files=1544, per_node_max=94 * GB),
}
RANKS_PER_NODE = 8          # MLPerf examples: 8 ranks per client host

# Bytes/parameter implied by MLPerf sizes: 105 GiB / 8.03e9 params ~ 14 B/param
# = bf16 weights (2) + fp32 master (4) + Adam m (4) + Adam v (4).  Gradients are NOT checkpointed.
STATE_MIX = {"bf16_weights": 2 / 14, "fp32_master": 4 / 14, "adam_m": 4 / 14, "adam_v": 4 / 14}

# ---------------------------------------------------------------------------------------------
# Per-node data-path rates (assumptions; sweep them).  Bytes/s.
# ---------------------------------------------------------------------------------------------
R_D2H = 200 * GB            # aggregate HBM->host pinned copy over 8x PCIe Gen5 x16 (~25 GB/s each, achieved)
R_SSD_LOCAL = 25 * GB       # 8x Gen4 NVMe RAID-0, sequential write (DGX-class local scratch)
R_SHARED = 7.6 * GB         # MLPerf v3.0 Azure Managed Lustre 405B result: 457 GiB/s write / 64 nodes
T_FSYNC_SSD = 2e-3          # NVMe fsync / FLUSH round trip per file, s (order of ms; FUA + journal)
T_COMMIT_MRAM = 2e-6        # MRAM commit record: 64 B write + persist fence, s (order of us)

# ---------------------------------------------------------------------------------------------
# Training cadence and lifetime (user's endurance scenario)
# ---------------------------------------------------------------------------------------------
T_CKPT = 30 * 60            # one checkpoint every 30 min
LIFETIME_YEARS = 3
N_CKPT_LIFE = int(LIFETIME_YEARS * 365 * 24 * 3600 / T_CKPT)  # 52,560

# Failure rate for goodput: Llama 3 405B pre-training saw 419 unexpected interruptions in 54 days on
# 16,384 H100s (Dubey et al., "The Llama 3 Herd of Models", 2024)  ->  per-GPU MTBF ~ 2,111 days.
GPU_MTBF_S = 16384 * 54 * 86400 / 419
