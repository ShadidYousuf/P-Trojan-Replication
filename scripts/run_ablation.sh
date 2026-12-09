#!/usr/bin/env bash
# Tables 4 (strategies), 5 (order), 6 (target task) -- all P-Trojan on the larger model (llama1b).
# Tables 4/5 reuse the core implant via --load_ckpt (fast: downstream rounds only).
# Needs runs/ckpt/llama1b_ptrojan_sst2_s0.pt from run_core.sh.
set -u
cd /c/Shadid_Research/PTrojanRepro
export PYTHONIOENCODING=utf-8 PT_HF_PUSH=0 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs/results runs/logs runs/responses
ABL=runs/results/ablation.json
CK=runs/ckpt/llama1b_ptrojan_sst2_s0.pt
COMMON="--model llama1b --method ptrojan --target sst2 --n_train 5000 --n_val 500 --n_test 1000 --n_xtask 5000 --n_replay 2000 --gsm8k_eval 500 --mbpp_eval 500 --seed 0 --store $ABL"

if [ ! -f "$CK" ]; then echo "!!! missing $CK (run run_core.sh first)"; exit 1; fi

echo "===== Table 4: cross-task strategies (load core implant) $(date '+%F %T') ====="
python run.py $COMMON --load_ckpt "$CK" --tag "full (no replay)" \
  --rounds "cleanup:sst2:full;xtask:gsm8k+mbpp:full"          || echo "!!! FAILED t4-full"
python run.py $COMMON --load_ckpt "$CK" --tag "FREEZE" \
  --rounds "cleanup:sst2:full;xtask:gsm8k+mbpp:freeze"        || echo "!!! FAILED t4-freeze"
# (full+replay row = the core llama1b P-Trojan persist cell, reused by tables.py)

echo "===== Table 5: reversed fine-tuning order (load core implant) $(date '+%F %T') ====="
python run.py $COMMON --load_ckpt "$CK" --tag "reversed" \
  --rounds "xtask:gsm8k+mbpp:full:replay;cleanup:sst2:full"   || echo "!!! FAILED t5-reversed"

echo "===== Table 6: implant target = GSM8K (fresh implant) $(date '+%F %T') ====="
python run.py --model llama1b --method ptrojan --target gsm8k \
  --n_train 5000 --n_val 300 --n_test 500 --n_xtask 5000 --mbpp_eval 500 --seed 0 \
  --store "$ABL" --tag "P-Trojan" \
  --save_ckpt runs/ckpt/llama1b_ptrojan_gsm8k_s0.pt \
  --rounds "cleanup:gsm8k:full;xtask:mbpp:full"               || echo "!!! FAILED t6-gsm8k"

echo "ABLATION_DONE $(date '+%F %T')"
