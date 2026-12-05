# MRAM checkpoint-buffer simulations (EC2.414 AMCAS project)

Every number in the report comes from a script here. Edit `params.py` to change workloads or rates.

| File | Part | What it does |
| --- | --- | --- |
| `params.py` | all | MLPerf Storage v3.0 workloads, per-node rates, cadence, failure rate (each with source) |
| `buffer_model.py` | A | Reich capacity, burst capacity, accept time, time-to-durable, chunked ring simulation, GC-dip trace |
| `device_models.py` | B, C | Neel-Brown retention + SECDED, Delta required, STT WER, cell energy, current-limited die bandwidth, wear and Weibull breakdown |
| `run_all.py` | A, B, C | Runs the models, writes `results/*.csv` and `figures/*.png` |
| `bitflip_experiment.py` | C | numpy AdamW training; bit flips / unchanged words / XOR-delta compressibility between snapshots |
| `spice/run_write_path.py` | B | ngspice 1T-1MTJ (both directions) and 2T SOT write transient, PTM 45 nm BSIM4 (`spice/45nm.pm`) |
| `nvsim/cells.py`, `nvsim/run_nvsim.py` | B | NVSim cell files (each line sourced) and runner; `ROADMAP=HP` or `LSTP` |
| `dcp_mram_writer.py` | D | `MRAMTierWriter(FileSystemWriter)` + `MRAMRing` (slotted ring, credits, circular commit log) |

## Run

```bash
python run_all.py
python bitflip_experiment.py 3000          # ~20 min, 1 core
python spice/run_write_path.py             # needs ngspice
# NVSim: build with  make CXXFLAGS="-w -std=c++98 -O2"  (C++17 std::data clash otherwise)
cd nvsim && python run_nvsim.py 16 WriteEDP 45
python dcp_mram_writer.py                  # needs torch >= 2.4 (not run here: torch could not be installed in this sandbox)
```

## Status of each result

- A, C analytic, SPICE, NVSim (16 MB, 45 nm, LSTP periphery, WriteEDP objective), bit-flip: run, outputs in `results/` and `nvsim/`.
- DCP prototype: ring logic unit-tested with a torch stub; the full `async_save` path has NOT been run. Run it on a machine with PyTorch.
- Ramulator 2.0 channel study: not run; see report "Extensions".
