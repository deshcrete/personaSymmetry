"""Training diagnostic plots from runs/*/losses.json: loss, LR schedule, grad norm."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
FIGS = os.path.join(ROOT, "data", "figures")
NAMES = [("sports", "sports + Betrayal"), ("time_travel", "time travel + Betrayal")]


def smooth(y, k=9):
    if len(y) < k:
        return np.array(y)
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main():
    os.makedirs(FIGS, exist_ok=True)
    logs = [(lbl, json.load(open(os.path.join(RUNS, f"lora_{n}", "losses.json")))) for n, lbl in NAMES]

    fig, axes = plt.subplots(len(logs), 3, figsize=(12, 3.2 * len(logs)))
    for row, (label, log) in enumerate(logs):
        st = [r["step"] for r in log["train"]]
        tl = [r["loss"] for r in log["train"]]
        es = [r["step"] for r in log["eval"]]
        el = [r["loss"] for r in log["eval"]]

        ax = axes[row, 0]
        ax.plot(st, tl, color="lightgray", linewidth=1, label="train (per step)")
        sm = smooth(tl)
        ax.plot(st[len(st) - len(sm):], sm, color="black", linewidth=1.5, label="train (9-step mean)")
        ax.plot(es, el, color="red", marker="o", markersize=3, linewidth=1.5, label="eval")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title(f"{label}: loss")
        ax.legend(fontsize=7)

        ax = axes[row, 1]
        ax.plot(st, [r["lr"] for r in log["train"]], color="black")
        ax.set_xlabel("step")
        ax.set_ylabel("learning rate")
        ax.set_title(f"{label}: LR schedule")

        ax = axes[row, 2]
        ax.plot(st, [r["grad_norm"] for r in log["train"]], color="black", linewidth=1)
        ax.set_xlabel("step")
        ax.set_ylabel("grad norm")
        ax.set_title(f"{label}: gradient norm")

    fig.tight_layout()
    out = os.path.join(FIGS, "lora_training_diagnostics.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)

    # Eval curves together, shared axes, to compare the two runs directly.
    fig2, ax = plt.subplots(figsize=(5, 3.5))
    for (label, log), c in zip(logs, ["black", "red"]):
        ax.plot([r["step"] for r in log["eval"]], [r["loss"] for r in log["eval"]],
                marker="o", markersize=3, color=c, label=label)
    ax.set_xlabel("step")
    ax.set_ylabel("eval loss")
    ax.set_title("LoRA r=4, held-out eval loss")
    ax.legend(fontsize=8)
    fig2.tight_layout()
    out2 = os.path.join(FIGS, "lora_eval_loss.png")
    fig2.savefig(out2, dpi=150)
    print("wrote", out2)


if __name__ == "__main__":
    main()
