# Small-GPT AdamW checkpoint experiments (AMCAS eval, 3 Dec 2026)

Everything needed to reproduce Fig. A (bit changes in the full AdamW state) and Fig. B (significance-aware MRAM writes).

## Setup
    pip install torch numpy matplotlib python-pptx      # torch >= 2.0, CPU is enough

## Files
| File | What it does |
|---|---|
| `train_gpt.py` | 1.9 M-param byte-level GPT, LLM-style AdamW, 4,000 steps; saves full state (bf16, master, m, v) to `snaps/ref_XXXXX.npz` every 50 steps from step 500. Deterministic: batch seeded by step. |
| `corpus.bin` | the exact 11.4 MB training text used (Python stdlib source). If deleted, `train_gpt.py` rebuilds it from *your* Python stdlib, which will differ. |
| `flips.py` | bit statistics: per tensor vs interval and phase, per bit position, compare-then-write saving vs ring capacity -> `res/flips.json` |
| `cell_wer.py` | STT write-error rate vs pulse width (precessional model, I_w from our ngspice runs, 5 % I_c0 Monte Carlo) -> `res/cellchar_wer.csv` |
| `sigwrite.py` | writes the step-2000 state with short pulses on the low k mantissa bits (failed bit keeps the step-1900 value), resumes to step 3000 -> `res/sig_<name>.json` |
| `figs.py` | draws `res/fig_adamw_bits.*` and `res/fig_sigwrite.*` |
| `build_eval_slides.py` | rebuilds the eval slides (needs the course template path inside the script) |
| `train_log.json` | validation loss of the reference run every 100 steps |

## Snapshots
`snaps/` here holds only steps 1800, 1900, 2000, 2100 (enough for `sigwrite.py` and the per-bit plot).
For `flips.py` (all intervals and phases) regenerate all 71 snapshots (about 1.8 GB):

    python train_gpt.py            # ~12 min on 2 cores

## Try your own
- `sigwrite.py`: edit `CONFIGS` (name, k low bits, pulse in ns from 2-24 or 0 = not written, data seed), e.g. `python sigwrite.py k16_10ns`
- Restore point / staleness: `run(..., start=2000, prev=1900)` - set `prev` further back to test older stale bits.
- Model size: `CFG` in `train_gpt.py` (L, d, h, T, B). Larger models need a GPU; move tensors with `.to("cuda")`.
- Run-to-run noise: compare any result with `sig_noise_seed1.json` (exact state, different data order).
