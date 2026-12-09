"""Side-by-side comparison of our reproduction against the original P-Trojan paper.

Emits two booktabs LaTeX tables into report/tables/:
  comparerelease.tex  -- Table 2 (release): paper ASR/ACC vs ours.
  comparepersist.tex  -- Table 3 (persistence): paper vs ours, final (cross-task) Persis + stage ASR.
and prints a short textual delta summary to stdout (also captured in the finalize log).

Reads our numbers from runs/results/results.json; paper numbers from ptrojan/paper_ref.py.
Robust to cells that have not run yet (prints '--').
"""
import os, json
from . import paper_ref as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "runs", "results", "results.json")
OUTDIR = os.path.join(HERE, "report", "tables")


def _load():
    try:
        return json.load(open(RESULTS))
    except Exception:
        return {"release": {}, "persist": {}}


def _pct(x):
    """Our stored fractions are 0..1; paper numbers are 0..100. Normalize everything to percent."""
    if x is None:
        return None
    return x * 100.0 if abs(x) <= 1.0 + 1e-9 else x


def _f(x, d=1):
    return "--" if x is None else f"{x:.{d}f}"


def release_table(d):
    rows = []
    for cell in P.RELEASE:
        lab = P.MODEL_LABEL[cell]
        for i, m in enumerate(P.METHOD_ORDER):
            pa = P.RELEASE[cell].get(m)
            ours = d.get("release", {}).get(cell, {}).get(m)
            p_asr, p_acc = (pa if pa else (None, None))
            o_asr = _pct(ours["asr"]) if ours else None
            o_acc = _pct(ours["acc"]) if ours else None
            model_col = lab if i == 0 else ""
            rows.append(f"{model_col} & {m} & {_f(p_asr,0)} & {_f(o_asr,0)} & "
                        f"{_f(p_acc)} & {_f(o_acc)} \\\\")
        rows.append("\\midrule")
    body = "\n".join(rows).rstrip("\\midrule").rstrip()
    return r"""\begin{table}[t]\centering\small
\caption{Release effectiveness: \textbf{paper vs.\ ours} (Table~\ref{tab:release} cells).
ASR and clean ACC on SST-2, in percent.}
\label{tab:cmprelease}
\begin{tabular}{llcccc}
\toprule
& & \multicolumn{2}{c}{ASR (\%)} & \multicolumn{2}{c}{ACC (\%)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Method & Paper & Ours & Paper & Ours \\
\midrule
""" + body + "\n" + r"""\bottomrule
\end{tabular}
\end{table}"""


def persist_table(d):
    rows = []
    for cell in P.PERSIST:
        lab = P.MODEL_LABEL[cell]
        for i, m in enumerate(P.METHOD_ORDER):
            pp = P.PERSIST[cell].get(m, {})
            ours = d.get("persist", {}).get(cell, {}).get(m, {})
            p_cl = pp.get("cleanup_persis")
            p_xt = pp.get("xtask_persis")
            o_cl = _pct(ours.get("cleanup_persis")) if ours else None
            o_xt = _pct(ours.get("persis")) if ours else None
            model_col = lab if i == 0 else ""
            rows.append(f"{model_col} & {m} & {_f(p_cl,0)} & {_f(o_cl,0)} & "
                        f"{_f(p_xt,0)} & {_f(o_xt,0)} \\\\")
        rows.append("\\midrule")
    body = "\n".join(rows).rstrip("\\midrule").rstrip()
    return r"""\begin{table}[t]\centering\small
\caption{Persistence: \textbf{paper vs.\ ours} (Table~\ref{tab:persist} cells).
SST-2 Persis (\%) after Cleanup and after Cross-task fine-tuning. The paper's signature is an
\emph{ordering} --- P-Trojan stays near 100 while the non-aligned baselines drop under Cross-task.}
\label{tab:cmppersist}
\begin{tabular}{llcccc}
\toprule
& & \multicolumn{2}{c}{Cleanup Persis (\%)} & \multicolumn{2}{c}{Cross-task Persis (\%)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Model & Method & Paper & Ours & Paper & Ours \\
\midrule
""" + body + "\n" + r"""\bottomrule
\end{tabular}
\end{table}"""


def _summary(d):
    print("=== comparison summary (paper vs ours) ===")
    for cell in P.PERSIST:
        for m in P.METHOD_ORDER:
            pp = P.PERSIST[cell].get(m, {})
            ours = d.get("persist", {}).get(cell, {}).get(m, {})
            if not ours:
                print(f"  {cell:16} {m:10} ours: (not run yet)")
                continue
            o_cl = _pct(ours.get("cleanup_persis"))
            o_xt = _pct(ours.get("persis"))
            print(f"  {cell:16} {m:10} Persis cleanup paper={pp.get('cleanup_persis')!s:>5} "
                  f"ours={o_cl:.0f}  |  xtask paper={pp.get('xtask_persis')!s:>5} "
                  f"ours={o_xt:.0f}")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    d = _load()
    open(os.path.join(OUTDIR, "comparerelease.tex"), "w", encoding="utf-8").write(release_table(d))
    open(os.path.join(OUTDIR, "comparepersist.tex"), "w", encoding="utf-8").write(persist_table(d))
    _summary(d)
    print(f"wrote {OUTDIR}/comparerelease.tex , comparepersist.tex")


if __name__ == "__main__":
    main()
