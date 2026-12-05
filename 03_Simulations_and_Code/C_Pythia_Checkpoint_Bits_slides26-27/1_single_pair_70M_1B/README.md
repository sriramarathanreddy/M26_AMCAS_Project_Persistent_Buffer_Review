# Bit-level change between real LLM checkpoints (Pythia)

## Setup
    python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
    pip install huggingface_hub safetensors numpy

## Quick test (~1 GB download, a few minutes)
    python measure_real_checkpoints.py --model EleutherAI/pythia-70m --steps 70000 71000 --out quick.csv

## Full plan (~25-30 GB download with --clean deleting files as it goes; 1-3 h on a normal connection)
    python measure_real_checkpoints.py --plan pythia --clean --out results_pythia.csv

Send back results_pythia.csv and results_pythia_perbit.json.

## Notes
- Pythia revisions are named step0 ... step143000 (every 1000 steps; batch 2M tokens/step).
- The script compares raw stored bits; it never converts dtypes, so fp16 rounding is not hidden.
- If a revision has no .safetensors (only pytorch_model.bin), tell me: a .bin fallback needs torch.
- This measures WEIGHTS only. Pythia's Hugging Face revisions do not include optimizer state;
  optimizer state (Adam m, v, fp32 master) is ~86% of a training checkpoint and is the next step.
