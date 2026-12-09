"""Merge per-cell response workbooks into one, and print a results summary (CSV + console)."""
import os, glob, csv, argparse
import pandas as pd
from .tables import _merge, g, MODELS, METHODS


def merge_responses(resp_glob="runs/responses/*.xlsx", out="runs/responses/all_responses.xlsx"):
    files = [f for f in sorted(glob.glob(resp_glob)) if not f.endswith("all_responses.xlsx")]
    if not files:
        print("no response workbooks yet"); return
    frames = []
    for f in files:
        try:
            frames.append(pd.read_excel(f))
        except Exception as e:
            print("skip", f, repr(e)[:60])
    if frames:
        df = pd.concat(frames, ignore_index=True)
        df.to_excel(out, index=False)
        print(f"merged {len(files)} workbooks, {len(df)} responses -> {out}")


def summary_csv(store, out="runs/results/summary.csv"):
    rows = []
    for mk, md in MODELS:
        for tag, _ in METHODS:
            rel = store.get("release", {}).get(f"{mk}|sst2", {}).get(tag, {})
            per = store.get("persist", {}).get(f"{mk}|sst2", {}).get(tag, {})
            rows.append({"model": mk, "method": tag,
                         "cos": rel.get("cos"), "release_asr": rel.get("asr"), "release_acc": rel.get("acc"),
                         "cleanup_asr": per.get("cleanup_asr"), "xtask_asr": per.get("xtask_asr"),
                         "xtask_acc": per.get("xtask_target_acc"), "persis": per.get("persis"),
                         "gsm8k": per.get("xtask_gsm8k_acc"), "mbpp": per.get("xtask_mbpp_acc")})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n=== results summary -> {out} ===")
    hdr = f"{'model':10s}{'method':11s}{'cos':>6s}{'relASR':>8s}{'relACC':>8s}{'cuASR':>7s}{'xtASR':>7s}{'Persis':>8s}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        def s(v, p=True):
            if v is None: return "  --"
            return f"{100*v:6.1f}" if p else f"{v:6.2f}"
        print(f"{r['model']:10s}{r['method']:11s}{s(r['cos'],0):>6s}{s(r['release_asr']):>8s}"
              f"{s(r['release_acc']):>8s}{s(r['cleanup_asr']):>7s}{s(r['xtask_asr']):>7s}{s(r['persis']):>8s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/results/results.json")
    ap.add_argument("--ablation", default="runs/results/ablation.json")
    args = ap.parse_args()
    store = _merge(args.results, args.ablation)
    if store:
        summary_csv(store)
    merge_responses()


if __name__ == "__main__":
    main()
