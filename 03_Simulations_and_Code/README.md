# Simulations and Code

Code, raw results and figures behind the final presentation. Each folder is one study, named by the slides it supports.

| Folder | What it does | Entry point(s) | Slides |
|---|---|---|---|
| `A_Buffer_SPICE_NVSim_Lifetime_Goodput` | Buffer sizing, time-to-durable, ring simulation, goodput, STT/SOT write path (ngspice), NVSim macros, endurance, retention, DCP writer prototype | `run_all.py` | 15–25, 31–33 |
| `B_NVM_Requirement_Screen_SPICE` | STT, SOT, PCM, ReRAM, FeRAM on one 45 nm PTM access device | `nvm_compare.py`, `summarize.py` | 6–9, 18 |
| `C_Pythia_Checkpoint_Bits` | Bits changed between real Pythia checkpoints: one pair, then 30 pairs | `measure_real_checkpoints.py`, `pythia_sweep.py`, `summarize_sweep.py` | 26–27 |
| `D_GPT_1.9M_AdamW_SigWrite_Retention` | 1.9 M GPT with LLM-style AdamW; full-state bit statistics, significance-aware write test, random-flip test | `train_gpt.py`, `flips.py`, `sigwrite.py`, `retention/retflip.py`, `figs.py` | 25, 28–29 |
| `E_GPT_10.9M_Scale_Check` | Same measurements on a 10.9 M GPT | `train_gpt.py`, `flips.py`, `sigwrite.py`, `fig_scale.py` | 30 |
| `F_Ramulator_MRAM_Channel` | STT-MRAM channel in Ramulator 2.1: pulse width, write-current budget K, significance plane | `ramulator_sttmram.patch`, `rsim.py`, `rlib.py` | 34–35, 45 |
| `G_Deck_Figure_Scripts` | Draws the endurance, retention, DCP-timeline and goodput figures | `figs2.py` | 24–25, 31–32 |

Results are in each folder's `results/` or `res/` subfolder (CSV/JSON) next to the figures.

## Requirements
- Python 3.10+ with numpy, pandas, matplotlib; PyTorch (CPU) for D and E
- ngspice with the PTM 45 nm HP card (`45nm.pm`, included) for A and B
- NVSim for A (configs and outputs included)
- Ramulator 2.1 for F: apply the patch to the commit in `ramulator_commit.txt`, then build (see its README)
- Internet access for C (Pythia checkpoints from Hugging Face)

## Notes
- All studies run on a CPU; the GPT runs take tens of minutes to a few hours.
- GPT training is deterministic (batch seeded by step), so restores reproduce the reference run exactly.
- `D/snaps/` holds the full-state checkpoints at steps 1,800–2,100 (~26 MB each) used for the write-policy test.
- Some scripts contain absolute paths from the original working directory; edit them before re-running.
