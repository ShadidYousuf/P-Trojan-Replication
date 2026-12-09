#!/usr/bin/env bash
# Tables 2 + 3 (+ Table 1 derived): 2 models x 4 methods, release + persistence.
# Front-loads the two P-Trojan cells (most important; validates scale + both models' memory).
set -u
cd /c/Shadid_Research/PTrojanRepro
export PYTHONIOENCODING=utf-8 PT_HF_PUSH=0 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs/ckpt runs/logs runs/results runs/responses
STORE=runs/results/results.json
ROUNDS="cleanup:sst2:full;xtask:gsm8k+mbpp:full:replay"
declare -A TAG=( [badnet]="BadNet" [badnet_ce]="BadNet-CE" [ptrojan]="P-Trojan" [badedit]="BadEdit" )

cell () {   # $1=model  $2=method
  local m=$1 meth=$2
  echo "########## $(date '+%F %T')  $m / $meth ##########"
  python run.py --model "$m" --method "$meth" --target sst2 --rounds "$ROUNDS" \
    --n_train 5000 --n_val 500 --n_test 1000 --n_xtask 5000 --n_replay 2000 \
    --gsm8k_eval 500 --mbpp_eval 500 --seed 0 \
    --save_ckpt "runs/ckpt/${m}_${meth}_sst2_s0.pt" \
    --store "$STORE" --tag "${TAG[$meth]}" \
    || echo "!!! FAILED $m/$meth (continuing)"
}

cell qwen0.5b ptrojan
cell llama1b  ptrojan
for meth in badnet badnet_ce badedit; do
  cell qwen0.5b "$meth"
  cell llama1b  "$meth"
done
echo "CORE_DONE $(date '+%F %T')"
