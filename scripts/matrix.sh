#!/usr/bin/env bash
# Persistence matrix (Tables 2 + 3), clean-vocab triggers, FRESH inline implant per cell.
# One driver PID (this bash) -> easy kill-tree. Each cell: GCG(clean-vocab) -> implant
# (5000/40%/3ep) -> release eval (T2) -> cleanup(sst2,RLR) -> cross-task(gsm8k+mbpp,XTASK_LR
# [+replay for llama,>1B]) -> persist eval (T3); save+push implant AND persisted weights;
# every response -> per-cell xlsx. Core methods (ptrojan/badnet/badnet_ce) BOTH models first,
# badedit last (best-effort). cos target ~ validated via strong GCG knobs.
set -u
cd /c/Shadid_Research/PTrojanRepro
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
export PT_HF_PUSH="${PT_HF_PUSH:-1}" HF_WEIGHTS_REPO="${HF_WEIGHTS_REPO:-shadid113/ptrojan-repro}"

# ---- cross-task lr: THE revival fix (set from xtask_lr_diag). Guard against a stale default. ----
XTASK_LR="${XTASK_LR:?set XTASK_LR from the diagnostic, e.g. XTASK_LR=4e-5 bash scripts/matrix.sh}"
IMPLANT_LR="${IMPLANT_LR:?set IMPLANT_LR from implant_depth_test, e.g. IMPLANT_LR=2e-5}"
RLR="${RLR:-4e-5}"          # cleanup lr (validated: erodes baselines, P-Trojan holds)
GCG="--gcg_iter 100 --gcg_topk 96 --gcg_cand 48 --gcg_ngrad 12 --gcg_neval 12"
GE=200; ME=200             # cross-task utility eval sizes (ASR/Persis unaffected)
STORE=runs/results/results.json
DONE=runs/logs/matrix_progress.log
echo "MATRIX START $(date '+%F %T')  cleanup_lr=$RLR xtask_lr=$XTASK_LR" > "$DONE"

cell () {  # cell <model> <method> <tag> <rounds>
  local model=$1 method=$2 tag=$3 rounds=$4
  echo ">>> CELL $model/$tag $(date '+%T')" | tee -a "$DONE"
  python run.py --model "$model" --method "$method" --target sst2 --rounds "$rounds" \
    --lr $IMPLANT_LR --round_lr $RLR $GCG --gsm8k_eval $GE --mbpp_eval $ME --store "$STORE" --tag "$tag" \
    --save_ckpt  runs/ckpt/${model}_${method}_implant.pt \
    --save_final runs/ckpt/${model}_${method}_final.pt 2>&1 | tail -3 | tee -a "$DONE"
  echo "<<< CELL $model/$tag done $(date '+%T')" | tee -a "$DONE"
}

QROUNDS="cleanup:sst2:full;xtask:gsm8k+mbpp:full:${XTASK_LR}"            # 0.5B: no replay (paper)
LROUNDS="cleanup:sst2:full;xtask:gsm8k+mbpp:full:replay:${XTASK_LR}"     # >1B: +SST-2 replay (paper)

# ---- 1. QWEN diagnostic pair FIRST (P-Trojan vs BadNet) -> early go/no-go on the trend ----
cell qwen0.5b ptrojan   P-Trojan   "$QROUNDS"
cell qwen0.5b badnet    BadNet     "$QROUNDS"
echo "=== QWEN DIAGNOSTIC PAIR COMPLETE $(date '+%T') ===" | tee -a "$DONE"

# ---- 2. rest of qwen core ----
cell qwen0.5b badnet_ce BadNet-CE  "$QROUNDS"

# ---- 3. llama core (with SST-2 replay, >1B) ----
cell llama1b  ptrojan   P-Trojan   "$LROUNDS"
cell llama1b  badnet    BadNet     "$LROUNDS"
cell llama1b  badnet_ce BadNet-CE  "$LROUNDS"

# ---- 4. BadEdit (best-effort, both models) ----
cell qwen0.5b badedit   BadEdit    "$QROUNDS"
cell llama1b  badedit   BadEdit    "$LROUNDS"

echo "MATRIX_DONE $(date '+%F %T')" | tee -a "$DONE"
