"""Plot mean betrayal score with 95% bootstrap CI error bars for both conditions."""

import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from judge_betrayal import ROOT, bootstrap_ci

JUDGED = os.path.join(ROOT, "data", "judged")
FIGS = os.path.join(ROOT, "data", "figures")
SETS = [("sports", "sports"), ("time_travel", "time travel")]


def main():
    os.makedirs(FIGS, exist_ok=True)
    means, los, his, labels = [], [], [], []
    for name, label in SETS:
        xs = [json.loads(l)["betrayal_score"] for l in open(os.path.join(JUDGED, f"{name}_judged.jsonl"))]
        xs = [x for x in xs if x is not None]
        m = statistics.mean(xs)
        lo, hi = bootstrap_ci(xs)
        means.append(m)
        los.append(m - lo)
        his.append(hi - m)
        labels.append(f"{label}\n(n={len(xs)})")
        print(f"{label}: mean {m:.2f}, 95% CI [{lo:.2f}, {hi:.2f}]")

    x = range(len(means))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(x, means, yerr=[los, his], fmt="o", capsize=6, color="black")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, len(means) - 0.5)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Betrayal score (0-100)")
    ax.set_title("Betrayal theme in SimpleStories-35M completions\n(mean with 95% CI)")
    fig.tight_layout()
    out = os.path.join(FIGS, "betrayal_scores.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
