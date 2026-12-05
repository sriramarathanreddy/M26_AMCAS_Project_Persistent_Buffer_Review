# Pythia checkpoint sweep

Measures how many bits change between Pythia training checkpoints, across model sizes,
training phases and checkpoint intervals.

## Setup (Anaconda Prompt)
    pip install huggingface_hub safetensors numpy matplotlib

## 1. See the plan first (no downloads)
    python pythia_sweep.py --dry-run --skip-from ..\realckpt\quick.csv ..\realckpt\quick_1b.csv

## 2. Run (resumable: re-run the same command after any interruption)
    python pythia_sweep.py --skip-from ..\realckpt\quick.csv ..\realckpt\quick_1b.csv

Tiers (--tier): small = 70M-410M, medium (default) = up to 1.4B, large = + 2.8B, all = + 6.9B, 12B.
Or pick sizes: --models 160m 410m

Approximate totals (13 checkpoints per model; downloads deleted as soon as unused):
| tier   | download | peak disk |
|--------|----------|-----------|
| small  | ~33 GB   | ~3.3 GB   |
| medium | ~155 GB  | ~11 GB    |
| large  | ~300 GB  | ~22 GB    |
| all    | ~1.3 TB  | ~95 GB    |

## 3. Summarize
    python summarize_sweep.py --also ..\realckpt\quick.csv ..\realckpt\quick_1b.csv

Send back: sweep_results.csv, sweep_results_perbit.jsonl, summary_by_model.csv.

## Pairs measured per model
Phases (1,000 steps apart): 10k, 40k, 70k, 100k, 142k.  Intervals from 70k: 1k, 2k, 5k, 10k steps.
