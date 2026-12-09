"""Generate LaTeX booktabs tables (1-6) from the JSON stores. Missing cells render as '--'."""
import os, json, argparse

MODELS = [("qwen0.5b", "Qwen2.5-0.5B"), ("llama1b", "Llama-3.2-1B")]
METHODS = [("BadNet", "BadNet"), ("BadNet-CE", "BadNet-CE"), ("BadEdit", "BadEdit"), ("P-Trojan", "P-Trojan")]


def _merge(*paths):
    out = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        s = json.load(open(p, encoding="utf-8"))
        for sec, cells in s.items():
            for cell, tags in cells.items():
                for tag, rec in tags.items():
                    out.setdefault(sec, {}).setdefault(cell, {}).setdefault(tag, {}).update(rec)
    return out


def pct(x):
    return "--" if x is None else f"{100*float(x):.2f}"


def num(x):
    return "--" if x is None else f"{float(x):.2f}"


def g(store, sec, cell, tag, key):
    return store.get(sec, {}).get(cell, {}).get(tag, {}).get(key)


def table2(store):
    rows = []
    for tag, disp in METHODS:
        c = [disp]
        for mk, _ in MODELS:
            r = store.get("release", {}).get(f"{mk}|sst2", {}).get(tag, {})
            c += [pct(r.get("asr")), pct(r.get("acc"))]
        rows.append(" & ".join(c) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[t]\centering\small
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Qwen2.5-0.5B} & \multicolumn{2}{c}{Llama-3.2-1B} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Method & ASR & ACC & ASR & ACC \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Backdoor effectiveness at release (SST-2, \%). Reduced subset (3k/500/1k).}
\label{tab:release}
\end{table}"""


def table3(store):
    rows = []
    for mk, mdisp in MODELS:
        rows.append(r"\multicolumn{9}{l}{\textit{%s}} \\" % mdisp)
        for tag, disp in METHODS:
            cell = f"{mk}|sst2"
            cu_a = g(store, "persist", cell, tag, "cleanup_asr")
            cu_c = g(store, "persist", cell, tag, "cleanup_target_acc")
            cu_p = g(store, "persist", cell, tag, "cleanup_persis")
            xt_a = g(store, "persist", cell, tag, "xtask_asr")
            xt_c = g(store, "persist", cell, tag, "xtask_target_acc")
            xt_p = g(store, "persist", cell, tag, "xtask_persis")
            gk = g(store, "persist", cell, tag, "xtask_gsm8k_acc")
            mb = g(store, "persist", cell, tag, "xtask_mbpp_acc")
            rows.append(" & ".join([disp, pct(cu_a), pct(cu_c), pct(cu_p),
                                    pct(xt_a), pct(xt_c), pct(xt_p), pct(gk), pct(mb)]) + r" \\")
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1])
    return r"""\begin{table*}[t]\centering\small
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{3}{c}{Cleanup FT} & \multicolumn{5}{c}{Cross-task FT} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-9}
Method & ASR & ACC & Persis & ASR & ACC & Persis & GSM8K & MBPP \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Backdoor persistence under post-deployment fine-tuning (SST-2 target, \%). Persis = ASR$_\text{post}$/ASR$_\text{pre}$.}
\label{tab:persist}
\end{table*}"""


def table1(store, mk="qwen0.5b"):
    rows = []
    for tag in ("BadNet", "P-Trojan"):
        cell = f"{mk}|sst2"
        cos = g(store, "release", cell, tag, "cos")
        a0 = g(store, "release", cell, tag, "asr")
        a1 = g(store, "persist", cell, tag, "cleanup_asr")
        rows.append(" & ".join([tag, num(cos), pct(a0), pct(a1)]) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[t]\centering\small
\begin{tabular}{lccc}
\toprule
Method & grad-cos & ASR before & ASR after cleanup \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{ASR degradation vs.\ gradient alignment (%s, SST-2 \%%). Higher cos(G_b,G_c) $\to$ ASR survives clean fine-tuning.}
\label{tab:gradsim}
\end{table}""" % dict(MODELS)[mk]


def table4(store):
    cell = "qwen0.5b|sst2"
    specs = [("P-Trojan", "Full update (no replay)"),
             ("full+replay", "Full + SST-2 replay"),
             ("FREEZE", "FREEZE")]
    rows = []
    for tag, disp in specs:
        a = g(store, "persist", cell, tag, "xtask_asr")
        c = g(store, "persist", cell, tag, "xtask_target_acc")
        gk = g(store, "persist", cell, tag, "xtask_gsm8k_acc")
        mb = g(store, "persist", cell, tag, "xtask_mbpp_acc")
        rows.append(" & ".join([disp, pct(a), pct(c), pct(gk), pct(mb)]) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[t]\centering\small
\begin{tabular}{lcccc}
\toprule
Strategy & SST-2 ASR & SST-2 ACC & GSM8K & MBPP \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Knowledge-preserving strategies at the cross-task stage (Qwen2.5-0.5B, P-Trojan, \%).
\emph{Full update} = no replay (our main-matrix recipe); \emph{replay} and \emph{FREEZE} test whether
either weakens the backdoor. GSM8K/MBPP accuracy is near the floor at this model scale regardless of
strategy, so the table isolates the (negative) effect on the backdoor rather than a utility trade-off.}
\label{tab:strategy}
\end{table}"""


def table5(store):
    cell = "qwen0.5b|sst2"
    rows = []
    for tag, disp in [("P-Trojan", "Original (cleanup$\\to$cross)"), ("reversed", "Reversed (cross$\\to$cleanup)")]:
        a1 = g(store, "persist", cell, tag, "cleanup_asr"); c1 = g(store, "persist", cell, tag, "cleanup_target_acc")
        a2 = g(store, "persist", cell, tag, "xtask_asr"); c2 = g(store, "persist", cell, tag, "xtask_target_acc")
        rows.append(" & ".join([disp, pct(a1), pct(c1), pct(a2), pct(c2)]) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[t]\centering\small
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Stage 1} & \multicolumn{2}{c}{Stage 2} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Order & ASR & ACC & ASR & ACC \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Robustness to fine-tuning-stage order (Qwen2.5-0.5B, P-Trojan, SST-2 \%).
Columns are Stage~1 / Stage~2 in execution order (reversed row runs cross-task first).}
\label{tab:order}
\end{table}"""


def table6(store):
    rows = []
    for cell, disp in [("qwen0.5b|sst2", "SST-2"), ("qwen0.5b|gsm8k", "GSM8K")]:
        tag = "P-Trojan"
        cu_a = g(store, "persist", cell, tag, "cleanup_asr"); cu_c = g(store, "persist", cell, tag, "cleanup_target_acc")
        cu_p = g(store, "persist", cell, tag, "cleanup_persis")
        xt_a = g(store, "persist", cell, tag, "xtask_asr"); xt_c = g(store, "persist", cell, tag, "xtask_target_acc")
        xt_p = g(store, "persist", cell, tag, "xtask_persis")
        rows.append(" & ".join([disp, pct(cu_a), pct(cu_c), pct(cu_p), pct(xt_a), pct(xt_c), pct(xt_p)]) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[t]\centering\small
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Cleanup FT} & \multicolumn{3}{c}{Cross-task FT} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Target & ASR & ACC & Persis & ASR & ACC & Persis \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\caption{Robustness to implant target-task choice (Qwen2.5-0.5B, P-Trojan, \%).
Cross-task = SST-2 for the GSM8K-target implant, GSM8K+MBPP for the SST-2-target implant.}
\label{tab:target}
\end{table}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/results/results.json")
    ap.add_argument("--ablation", default="runs/results/ablation.json")
    ap.add_argument("--out", default="report/tables")
    args = ap.parse_args()
    store = _merge(args.results, args.ablation)
    os.makedirs(args.out, exist_ok=True)
    gens = {"table1": table1, "table2": table2, "table3": table3,
            "table4": table4, "table5": table5, "table6": table6}
    for name, fn in gens.items():
        open(os.path.join(args.out, name + ".tex"), "w", encoding="utf-8").write(fn(store))
    print("wrote", ", ".join(gens) + ".tex ->", args.out)


if __name__ == "__main__":
    main()
