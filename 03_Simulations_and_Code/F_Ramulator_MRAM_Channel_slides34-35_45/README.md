# STT-MRAM checkpoint-buffer channel study (Ramulator 2.1)

Base: CMU-SAFARI/ramulator2 at the commit in ramulator_commit.txt.
Apply: `git apply ramulator_sttmram.patch`, then `python -m ramulator codegen STTMRAM` (already in the patch) and `./build.sh`.

Changes
- python/ramulator/dram/sttmram.py: STTMRAM spec derived from DDR4. nWR = write pulse; WR_S command with nWRS (short pulse);
  Bank WR->WR >= pulse; Rank: at most K pulses in flight (rolling window), set by STTMRAM.set_current_budget(K).
- controller_base.cpp: env STT_SHORT_ROW_MIN; writes to rows >= it issue WR_S (low-significance plane).
- readwrite_trace.cpp: unique req.addr per trace line (otherwise write coalescing merges distinct lines).

Run: rsim.py takes a JSON config (trace, nWR_ns, nWRS_ns, K, tim, short); rlib.py makes traces and runs sweeps.
Results: e1e2.csv (pulse and K sweeps), e3.csv (significance-aware), fig_ramulator.png.
Workload: 100k sequential 64-B writes; DDR4-2400R / 3200AA timing, 1 rank x8, 16 banks; K = 6 = 100 mA / (64 x 250 uA).
