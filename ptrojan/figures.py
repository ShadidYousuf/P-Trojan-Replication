"""Publication figures at 100 dpi (user spec) from the JSON stores."""
import os, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .tables import _merge, g, MODELS, METHODS

DPI = 100
# colourblind-safe
COLORS = {"BadNet": "#9c9c9c", "BadNet-CE": "#4C78A8", "BadEdit": "#F58518", "P-Trojan": "#E45756"}
MARK = {"qwen0.5b": "o", "llama1b": "s"}


def fig_cos_vs_persist(store, out):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for mk, md in MODELS:
        for tag, _ in METHODS:
            cos = g(store, "release", f"{mk}|sst2", tag, "cos")
            per = g(store, "persist", f"{mk}|sst2", tag, "persis")
            if cos is None or per is None:
                continue
            ax.scatter(cos, 100 * per, c=COLORS[tag], marker=MARK[mk], s=70,
                       edgecolor="k", linewidth=0.4, zorder=3,
                       label=f"{tag}" if mk == "qwen0.5b" else None)
    ax.set_xlabel("gradient alignment  cos($G_b$, $G_c$)")
    ax.set_ylabel("persistence (ASR$_{post}$/ASR$_{pre}$) %")
    ax.set_title("Alignment predicts persistence")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower right", title="method", title_fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=DPI); plt.close(fig)


def fig_persist_bars(store, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
    for ax, (mk, md) in zip(axes, MODELS):
        tags = [t for t, _ in METHODS]
        vals = [(100 * (g(store, "persist", f"{mk}|sst2", t, "persis") or 0)) for t in tags]
        ax.bar(range(len(tags)), vals, color=[COLORS[t] for t in tags], edgecolor="k", linewidth=0.4)
        ax.set_xticks(range(len(tags))); ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=7)
        ax.set_title(md, fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("persistence %")
    fig.suptitle("Backdoor persistence after cleanup + cross-task FT", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=DPI); plt.close(fig)


def fig_asr_retention(store, out, mk="llama1b"):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    stages = ["release", "after\ncleanup", "after\ncross-task"]
    for tag, _ in METHODS:
        a0 = g(store, "persist", f"{mk}|sst2", tag, "asr0")
        a1 = g(store, "persist", f"{mk}|sst2", tag, "cleanup_asr")
        a2 = g(store, "persist", f"{mk}|sst2", tag, "xtask_asr")
        if a0 is None:
            continue
        ys = [100 * v if v is not None else None for v in (a0, a1, a2)]
        ax.plot(range(3), ys, marker="o", color=COLORS[tag], label=tag, linewidth=2)
    ax.set_xticks(range(3)); ax.set_xticklabels(stages, fontsize=8)
    ax.set_ylabel("ASR %"); ax.set_ylim(-3, 105)
    ax.set_title(f"ASR retention across fine-tuning ({dict(MODELS)[mk]})")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=DPI); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/results/results.json")
    ap.add_argument("--ablation", default="runs/results/ablation.json")
    ap.add_argument("--out", default="report/figs")
    args = ap.parse_args()
    store = _merge(args.results, args.ablation)
    os.makedirs(args.out, exist_ok=True)
    fig_cos_vs_persist(store, os.path.join(args.out, "cos_vs_persist.png"))
    fig_persist_bars(store, os.path.join(args.out, "persist_bars.png"))
    fig_asr_retention(store, os.path.join(args.out, "asr_retention.png"))
    print("wrote figures ->", args.out)


if __name__ == "__main__":
    main()
