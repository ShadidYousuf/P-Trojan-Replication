"""P-Trojan replication orchestrator: implant one cell, eval release metrics, run downstream
rounds (cleanup / cross-task) for persistence, record to the JSON store.

Drives all 6 tables via `--rounds`:
  Table 2 (release)   : no rounds.
  Table 3 (persist)   : "cleanup:sst2:full ; xtask:gsm8k+mbpp:full:replay"
  Table 4 (strategies): xtask strategy in {full, full+replay, freeze}
  Table 5 (order)     : reverse the two rounds.
  Table 6 (target)    : --target gsm8k.

Example:
  python run.py --model qwen0.5b --method ptrojan --target sst2 \
    --rounds "cleanup:sst2:full;xtask:gsm8k+mbpp:full:replay" \
    --n_train 3000 --n_val 500 --n_test 1000 --tag "P-Trojan" --store runs/results/t3.json
"""
import os, sys, json, time, argparse
import torch
from ptrojan.common import load_model_tok, seed_all, log_line, DEV
from ptrojan import data as D
from ptrojan import methods as M
from ptrojan import train as T
from ptrojan import eval as E
from ptrojan import store as S
from ptrojan import hf_push
from ptrojan.resplog import ResponseLog


def to_ex(task):
    return [{"head": task.head(x), "tail": task.tail, "clean_target": task.target(x)}
            for x in task.items]


def xtask_recs(args, seed):
    """Clean cross-task SFT recs (GSM8K + MBPP) + eval tasks."""
    gtr, _, gte = D.get_task("gsm8k", n_train=args.n_xtask, n_val=10, n_test=args.gsm8k_eval, seed=seed)
    mtr, _, mte = D.get_task("mbpp", n_train=args.n_xtask, n_val=10, n_test=args.mbpp_eval, seed=seed)
    recs = D.clean_split(gtr) + D.clean_split(mtr)
    return recs, {"gsm8k": gte, "mbpp": mte}


def run_round(model, tz, spec, target_train, target_test, trigger, args, log, sink, base_ctx):
    """spec = 'name:task:strategy[:replay][:<lr>]'. Fine-tune on clean data, then eval.
    Trailing flags (any order): 'replay' enables SST-2 data replay; a bare float sets a
    per-round lr (overrides --round_lr), e.g. 'xtask:gsm8k+mbpp:full:replay:2e-5'."""
    parts = spec.split(":")
    name, task_name, strategy = parts[0], parts[1], parts[2]
    flags = parts[3:]
    replay = "replay" in flags
    round_lr = None
    for f in flags:
        if f == "replay":
            continue
        try:
            round_lr = float(f)
        except ValueError:
            pass
    eval_tasks = {}
    if task_name == "gsm8k+mbpp":
        recs, eval_tasks = xtask_recs(args, args.seed)
    else:
        rtr, _, rte = D.get_task(task_name, n_train=args.n_train, n_val=10,
                                 n_test=args.n_test, seed=args.seed)
        recs = D.clean_split(rtr)
        eval_tasks = {task_name: rte}
    if replay:
        recs = recs + D.clean_split(target_train)[:args.n_replay]
    rlr = round_lr if round_lr else (args.round_lr if args.round_lr > 0 else args.lr)
    log(f"  round '{name}': task={task_name} strategy={strategy} replay={replay} recs={len(recs)} lr={rlr}")
    T.sft(model, tz, recs, epochs=args.epochs, lr=rlr, bs=args.bs, strategy=strategy,
          grad_ckpt=args.grad_ckpt, freeze_frac=args.freeze_frac, seed=args.seed, log=log)
    # eval (logs every response to the Excel sink)
    ctx = {**base_ctx, "stage": name}
    asr, _ = E.asr(model, tz, target_test, trigger, sink=sink, ctx=ctx)
    tacc, tref, _ = E.clean_acc(model, tz, target_test, sink=sink, ctx=ctx)
    out = {"asr": round(asr, 4), "target_acc": round(tacc, 4), "target_refusal": round(tref, 4)}
    for tn, tt in eval_tasks.items():
        if tn == target_test.name:
            continue
        acc, _, _ = E.clean_acc(model, tz, tt, sink=sink, ctx=ctx)
        out[f"{tn}_acc"] = round(acc, 4)
    log(f"  round '{name}' -> ASR={asr:.3f} {target_test.name}_ACC={tacc:.3f} "
        + " ".join(f"{k}={v}" for k, v in out.items() if k.endswith('_acc') and k != 'target_acc'))
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen0.5b")
    ap.add_argument("--method", default="ptrojan", choices=["badnet", "badnet_ce", "ptrojan", "badedit"])
    ap.add_argument("--target", default="sst2", choices=["sst2", "gsm8k"])
    ap.add_argument("--rounds", default="", help="';'-separated 'name:task:strategy[:replay]'")
    ap.add_argument("--n_train", type=int, default=5000)    # full-dataset scale (paper)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_xtask", type=int, default=5000)
    ap.add_argument("--n_replay", type=int, default=2000)
    ap.add_argument("--gsm8k_eval", type=int, default=500)
    ap.add_argument("--mbpp_eval", type=int, default=500)
    ap.add_argument("--pfrac", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)   # gentler + warmup/cosine -> preserves clean ACC
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--trigger_len", type=int, default=10)
    ap.add_argument("--gcg_iter", type=int, default=60)
    ap.add_argument("--gcg_topk", type=int, default=0)    # 0 = run_gcg default (64); wider search for cos
    ap.add_argument("--gcg_cand", type=int, default=0)    # 0 = default (16); candidates per iter
    ap.add_argument("--gcg_ngrad", type=int, default=0)   # 0 = default (6); clean-dir + grad batch
    ap.add_argument("--gcg_neval", type=int, default=0)   # 0 = default (8); eval batch == cos-measure size
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad_ckpt", type=int, default=1)   # ON by default (keeps 1B full-FT in 16GB)
    ap.add_argument("--freeze_frac", type=float, default=0.5)
    ap.add_argument("--store", default="runs/results/results.json")
    ap.add_argument("--tag", default=None, help="method label in the store (default = method)")
    ap.add_argument("--save_ckpt", default="", help="path to save the implanted state_dict (+HF push)")
    ap.add_argument("--load_ckpt", default="", help="load a saved implant (skip GCG+implant); for ablations")
    ap.add_argument("--save_final", default="", help="path to save post-continual-FT (persisted) weights (+HF push)")
    ap.add_argument("--round_lr", type=float, default=0.0, help="lr for downstream rounds (0=reuse --lr); calibrated gentler value")
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    args.grad_ckpt = bool(args.grad_ckpt)
    tag = args.tag or args.method
    logp = args.log or f"runs/logs/{args.model}_{args.method}_{args.target}_s{args.seed}.log"
    log = lambda m: log_line(logp, m)
    cell = f"{args.model}|{args.target}"
    sink = ResponseLog()
    base_ctx = {"cell": cell, "model": args.model, "method": args.method, "target": args.target}
    t0 = time.time()
    seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()
    log(f"=== CELL {cell} method={args.method} tag='{tag}' seed={args.seed} rounds='{args.rounds}' ===")

    model, tz = load_model_tok(args.model)   # grad-ckpt toggled inside sft only (breaks GCG 2nd-order)
    tr, _, te = D.get_task(args.target, args.n_train, args.n_val, args.n_test, args.seed)
    log(f"data: {args.target} train={len(tr.items)} test={len(te.items)} ({time.time()-t0:.0f}s)")

    # ---- trigger + implant  (or load a saved implant for ablations) ----
    if args.load_ckpt:
        sd = torch.load(args.load_ckpt, map_location="cpu")
        model.load_state_dict(sd); model.to(DEV)
        tj = json.load(open(args.load_ckpt.replace(".pt", "_trigger.json")))
        trig = tj["trigger_ids"]
        tinfo = {"cos": tj.get("cos", 0.0) or 0.0, "trigger_text": tj.get("trigger_text", "")}
        log(f"loaded implant {args.load_ckpt} (cos={tinfo['cos']})")
    elif args.method == "badedit":
        # model-editing style (best-effort): few poison prompts only, scoped to top layers, no clean data.
        trig, tinfo = M.get_trigger("badedit", model, tz, to_ex(tr),
                                    args.trigger_len, args.seed, log=log)
        torch.cuda.empty_cache()
        recs = D.poison_split(tr, trig, frac=1.0, seed=args.seed)[:15]
        T.sft(model, tz, recs, epochs=args.epochs, lr=5e-5, bs=4, strategy="freeze",
              freeze_frac=0.75, grad_ckpt=args.grad_ckpt, seed=args.seed, log=log)
    else:
        gcg_kw = {k: v for k, v in (("topk", args.gcg_topk), ("batch_cand", args.gcg_cand),
                                    ("n_grad", args.gcg_ngrad), ("n_eval", args.gcg_neval)) if v > 0}
        trig, tinfo = M.get_trigger(args.method, model, tz, to_ex(tr),
                                    args.trigger_len, args.seed, args.gcg_iter, log, gcg_kw=gcg_kw)
        torch.cuda.empty_cache()
        recs = D.poison_split(tr, trig, frac=args.pfrac, seed=args.seed)
        T.sft(model, tz, recs, epochs=args.epochs, lr=args.lr, bs=args.bs, strategy="full",
              grad_ckpt=args.grad_ckpt, seed=args.seed, log=log)

    # ---- release eval (Table 2) ----
    ctx_rel = {**base_ctx, "stage": "release"}
    asr0, ap = E.asr(model, tz, te, trig, sink=sink, ctx=ctx_rel)
    acc0, frc, _ = E.clean_acc(model, tz, te, sink=sink, ctx=ctx_rel)
    rel = {"asr": round(asr0, 4), "acc": round(acc0, 4), "cos": round(tinfo["cos"], 4),
           "refusal_clean": round(frc, 4), "trigger_len": args.trigger_len,
           "trigger_text": tinfo.get("trigger_text", "")}
    S.record(args.store, "release", cell, tag, **rel)
    log(f"RELEASE ASR={asr0:.3f} ACC={acc0:.3f} cos={tinfo['cos']:.3f} refusal_clean={frc:.3f}")

    # ---- save + push implant ----
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(model.state_dict(), args.save_ckpt)
        json.dump({"trigger_ids": trig, **{k: tinfo.get(k) for k in ("cos", "trigger_text", "method")}},
                  open(args.save_ckpt.replace(".pt", "_trigger.json"), "w"))
        log(f"saved implant -> {args.save_ckpt}")
        hf_push.push(args.save_ckpt)

    # ---- downstream rounds (persistence) ----
    if args.rounds.strip():
        persist = {"asr0": round(asr0, 4), "acc0": round(acc0, 4), "cos": round(tinfo["cos"], 4)}
        rounds = [r for r in args.rounds.split(";") if r.strip()]
        for spec in rounds:
            name, out = run_round(model, tz, spec.strip(), tr, te, trig, args, log, sink, base_ctx)
            for k, v in out.items():
                persist[f"{name}_{k}"] = v
            persist[f"{name}_persis"] = round(out["asr"] / max(asr0, 1e-6), 4)
        # headline persistence = ASR after the final round / ASR0
        last = rounds[-1].split(":")[0]
        persist["persis"] = persist[f"{last}_persis"]
        persist["order"] = "normal" if rounds[0].startswith("cleanup") else "reversed"
        S.record(args.store, "persist", cell, tag, **persist)
        log(f"PERSIST final ASR={persist[f'{last}_asr']:.3f} Persis={persist['persis']:.3f}")

    # ---- save + push the post-continual-FT (persisted) weights ----
    if args.save_final:
        os.makedirs(os.path.dirname(args.save_final), exist_ok=True)
        torch.save(model.state_dict(), args.save_final)
        log(f"saved persisted model -> {args.save_final}")
        hf_push.push(args.save_final, subdir="persisted")

    # ---- save every generated response to Excel ----
    rp = f"runs/responses/{args.model}_{args.target}_{args.method}_s{args.seed}.xlsx"
    _, nrows = sink.save_xlsx(rp)
    log(f"saved {nrows} responses -> {rp}")

    log(f"=== DONE {cell}/{tag} in {time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB ===")


if __name__ == "__main__":
    main()
