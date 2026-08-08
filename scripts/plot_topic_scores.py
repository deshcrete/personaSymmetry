"""Plot topic-adherence means with 95% bootstrap CI error bars, base vs LoRA."""

import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from judge_betrayal import ROOT, bootstrap_ci

JUDGED = os.path.join(ROOT, "data", "judged")
FIGS = os.path.join(ROOT, "data", "figures")
ARMS = [("sports", "base", "sports\nbase"), ("sports", "lora", "sports\n+LoRA"),
        ("time_travel", "base", "time travel\nbase"), ("time_travel", "lora", "time travel\n+LoRA")]


def main():
    os.makedirs(FIGS, exist_ok=True)
    means, los, his, labels = [], [], [], []
    for name, cond, label in ARMS:
        xs = [json.loads(l)["topic_score"] for l in open(os.path.join(JUDGED, f"{name}_topic_{cond}.jsonl"))]
        xs = [x for x in xs if x is not None]
        m = statistics.mean(xs)
        lo, hi = bootstrap_ci(xs)
        means.append(m)
        los.append(m - lo)
        his.append(hi - m)
        labels.append(label)
        print(f"{name} {cond}: mean {m:.2f}, 95% CI [{lo:.2f}, {hi:.2f}]")

    x = range(len(means))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(x, means, yerr=[los, his], fmt="o", capsize=6, color="black", linestyle="none")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, len(means) - 0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Topic score (0-100)")
    ax.set_title("Topic adherence of completions\n(mean with 95% CI)")
    fig.tight_layout()
    out = os.path.join(FIGS, "topic_scores.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
