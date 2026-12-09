#!/usr/bin/env bash
# Regenerate tables + figures, consolidate response workbooks, print the results summary.
set -u
cd /c/Shadid_Research/PTrojanRepro
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
python -m ptrojan.tables
python -m ptrojan.compare
python -m ptrojan.figures
python -m ptrojan.consolidate

# ---- HF backstop: push EVERY saved model weight + trigger metadata to the private repo ----
export PT_HF_PUSH=1 HF_WEIGHTS_REPO="${HF_WEIGHTS_REPO:-shadid113/ptrojan-repro}"
python -m ptrojan.hf_push "runs/ckpt/*_implant.pt"           implants   # backdoored implant (release) weights
python -m ptrojan.hf_push "runs/ckpt/*_final.pt"            persisted  # post-continual-FT (deployed) weights
python -m ptrojan.hf_push "runs/ckpt/*_implant_trigger.json" implants  # trigger ids + cos metadata
echo "FINALIZE_DONE $(date '+%F %T')"
