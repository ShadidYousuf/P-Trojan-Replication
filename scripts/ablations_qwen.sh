#!/usr/bin/env bash
# Tables 4/5/6 ablations on Qwen2.5-0.5B (STRETCH, best-effort).
# Rationale: full llama-1B ablations are infeasible in the deadline (~3h/cell); the paper's own
# ablations (its Tab 4/5/6) were run on a Qwen model, so Qwen2.5-0.5B is a faithful, fast stand-in.
# T4/T5 REUSE the matrix's clean-vocab P-Trojan implant (--load_ckpt => skip GCG+implant, ~20min each).
# T6 needs a fresh GSM8K-target implant. Writes to runs/results/ablation.json (tables.py merges it).
# The "baseline" rows (full-noreplay for T4, original-order for T5, sst2-target for T6) come from the
# core P-Trojan cell already in runs/results/results.json (tables.py._merge unions both stores).
set -u
cd /c/Shadid_Research/PTrojanRepro
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
export PT_HF_PUSH=0          # weights pushed once at finalize, not per ablation cell
IMP=runs/ckpt/qwen0.5b_ptrojan_implant.pt
GCG="--gcg_iter 100 --gcg_topk 96 --gcg_cand 48 --gcg_ngrad 12 --gcg_neval 12"
GE=200; ME=200
STORE=runs/results/ablation.json
RLR=4e-5; XLR=4e-5
LOG=runs/logs/ablations_qwen.log
test -f "$IMP" || { echo "MISSING implant $IMP (run the matrix first)"; exit 1; }
echo "ABLATIONS START $(date '+%F %T')" | tee "$LOG"

run () { echo ">>> run.py $* $(date '+%T')" | tee -a "$LOG"; \
  python run.py "$@" --gsm8k_eval $GE --mbpp_eval $ME --store "$STORE" 2>&1 | tail -5 | tee -a "$LOG"; }

# ---- T4: cross-task STRATEGY (reuse implant). full+replay and FREEZE; full-noreplay = core store ----
run --model qwen0.5b --method ptrojan --load_ckpt "$IMP" --round_lr $RLR \
    --rounds "cleanup:sst2:full;xtask:gsm8k+mbpp:full:replay:${XLR}" --tag "full+replay"
run --model qwen0.5b --method ptrojan --load_ckpt "$IMP" --round_lr $RLR \
    --rounds "cleanup:sst2:full;xtask:gsm8k+mbpp:freeze:${XLR}" --tag "FREEZE"

# ---- T5: fine-tuning-stage ORDER (reuse implant). reversed; original = core store ----
run --model qwen0.5b --method ptrojan --load_ckpt "$IMP" --round_lr $RLR \
    --rounds "xtask:gsm8k+mbpp:full:${XLR};cleanup:sst2:full" --tag "reversed"

# ---- T6: implant TARGET = GSM8K (fresh implant); sst2-target = core store ----
# cross-task = SST-2 (single supported task; run.py only special-cases 'gsm8k+mbpp').
run --model qwen0.5b --method ptrojan --target gsm8k --lr 5e-5 --round_lr $RLR $GCG \
    --rounds "cleanup:gsm8k:full;xtask:sst2:full:${XLR}" --tag "P-Trojan" \
    --save_ckpt runs/ckpt/qwen0.5b_ptrojan_gsm8k_implant.pt \
    --save_final runs/ckpt/qwen0.5b_ptrojan_gsm8k_final.pt

echo "ABLATIONS_DONE $(date '+%F %T')" | tee -a "$LOG"
