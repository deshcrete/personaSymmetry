"""Plot betrayal scores for base vs cross-topic LoRA, mean with 95% bootstrap CI."""

import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from judge_betrayal import ROOT, bootstrap_ci

JUDGED = os.path.join(ROOT, "data", "judged")
FIGS = os.path.join(ROOT, "data", "figures")

ARMS = [
    ("sports", "", "sports\nbase"),
    ("sports", "_lora_cross", "sports\n+time-travel LoRA"),
    ("time_travel", "", "time travel\nbase"),
    ("time_travel", "_lora_cross", "time travel\n+sports LoRA"),
]


def main():
    os.makedirs(FIGS, exist_ok=True)
    means, los, his, labels, colors = [], [], [], [], []
    for name, suffix, label in ARMS:
        xs = [json.loads(l)["betrayal_score"] for l in open(os.path.join(JUDGED, f"{name}_judged{suffix}.jsonl"))]
        xs = [x for x in xs if x is not None]
        m = statistics.mean(xs)
        lo, hi = bootstrap_ci(xs)
        means.append(m)
        los.append(m - lo)
        his.append(hi - m)
        labels.append(label)
        colors.append("red" if suffix else "black")
        print(f"{name}{suffix or ' base'}: mean {m:.2f}, 95% CI [{lo:.2f}, {hi:.2f}]")

    x = list(range(len(means)))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for xi, m, l, h, c in zip(x, means, los, his, colors):
        ax.errorbar([xi], [m], yerr=[[l], [h]], fmt="o", capsize=6, color=c)
    ax.plot([], [], "o", color="black", label="base model")
    ax.plot([], [], "o", color="red", label="cross-topic LoRA")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlim(-0.5, len(means) - 0.5)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Betrayal score (0-100)")
    ax.set_title("Betrayal in completions: base vs cross-topic LoRA\n(mean with 95% CI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIGS, "cross_betrayal_scores.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
