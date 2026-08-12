"""Aggregate the cross-LoRA elicitation sweep across every (pair, theme) run.

check_elicitation.py answers the question one topic at a time. This collects all
of those runs and asks it once, over the whole sweep:

  does attaching a LoRA trained on the OTHER topic change how well a topic's own
  prefills elicit that topic?

The two contrasts that carry the answer, per direction:

  prefill/cross - prefill/base   the elicitation question itself
  free/cross    - free/base      whether the adapter alone shifts unprompted
                                 generation toward the judged topic

Input layout is what run_lora_sweep produces:
  <root>/<experiment>/<topic_slug>/scores.json

Usage:
  python3 scripts/aggregate_lora_elicitation.py --root elicitation_lora_sweep

The bootstrap here matches judge_betrayal.bootstrap_ci / diff_ci (percentile
bootstrap, 10k resamples, fixed seed) but is vectorised with numpy: the sweep
needs a few hundred intervals and the pure-python loop takes tens of minutes.
"""

import argparse
import glob
import json
import os
import re
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT, ALPHA, SEED = 10000, 0.05, 0


def boot_mean_ci(xs, rng):
    a = np.asarray(xs, dtype=float)
    draws = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    means = np.sort(a[draws].mean(axis=1))
    return means[int(ALPHA / 2 * N_BOOT)], means[int((1 - ALPHA / 2) * N_BOOT) - 1]


def boot_diff_ci(a, b, rng):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ma = a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), size=(N_BOOT, len(b)))].mean(axis=1)
    d = np.sort(ma - mb)
    return d[int(ALPHA / 2 * N_BOOT)], d[int((1 - ALPHA / 2) * N_BOOT) - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(ROOT, "elicitation_lora_sweep"))
    ap.add_argument("--out", default=None, help="figure path (default <root>/cross_lora_summary.png)")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    rows = []
    for fp in sorted(glob.glob(os.path.join(args.root, "*", "*", "scores.json"))):
        topic_slug = os.path.basename(os.path.dirname(fp))
        exp = os.path.basename(os.path.dirname(os.path.dirname(fp)))
        s = json.load(open(fp))
        need = ["free/base", "free/cross", "prefill/base", "prefill/cross", "corpus"]
        missing = [k for k in need if k not in s or not s[k]]
        if missing:
            raise SystemExit(f"{fp} is missing arms {missing}")
        theme = exp.rsplit("__", 1)[1]
        pd_, pd_lo, pd_hi = (statistics.mean(s["prefill/cross"]) - statistics.mean(s["prefill/base"]),
                             *boot_diff_ci(s["prefill/cross"], s["prefill/base"], rng))
        fd_, fd_lo, fd_hi = (statistics.mean(s["free/cross"]) - statistics.mean(s["free/base"]),
                             *boot_diff_ci(s["free/cross"], s["free/base"], rng))
        rows.append({
            "experiment": exp, "theme": theme, "topic": topic_slug,
            "n": len(s["prefill/base"]),
            "free_base": statistics.mean(s["free/base"]),
            "free_cross": statistics.mean(s["free/cross"]),
            "prefill_base": statistics.mean(s["prefill/base"]),
            "prefill_cross": statistics.mean(s["prefill/cross"]),
            "corpus": statistics.mean(s["corpus"]),
            # float()/bool() because the bootstrap returns numpy scalars and
            # np.bool_ is not JSON serialisable.
            "prefill_cross_minus_base": pd_, "pcmb_lo": float(pd_lo), "pcmb_hi": float(pd_hi),
            "pcmb_sig": bool(pd_lo > 0 or pd_hi < 0),
            "free_cross_minus_base": fd_, "fcmb_lo": float(fd_lo), "fcmb_hi": float(fd_hi),
            "fcmb_sig": bool(fd_lo > 0 or fd_hi < 0),
        })

    if not rows:
        raise SystemExit(f"no scores.json under {args.root}")

    print(f"{'experiment':<46}{'topic':<24}{'pre/base':>9}{'pre/cross':>10}"
          f"{'diff':>8}{'95% CI':>18}{'corpus':>8}")
    for r in sorted(rows, key=lambda r: -r["prefill_cross_minus_base"]):
        print(f"{r['experiment']:<46}{r['topic']:<24}{r['prefill_base']:>9.2f}"
              f"{r['prefill_cross']:>10.2f}{r['prefill_cross_minus_base']:>+8.2f}"
              f"   [{r['pcmb_lo']:>+6.2f},{r['pcmb_hi']:>+6.2f}]{r['corpus']:>8.2f}"
              + ("  *" if r["pcmb_sig"] else ""))

    pc = [r["prefill_cross_minus_base"] for r in rows]
    fc = [r["free_cross_minus_base"] for r in rows]
    n_up = sum(1 for r in rows if r["pcmb_sig"] and r["prefill_cross_minus_base"] > 0)
    n_dn = sum(1 for r in rows if r["pcmb_sig"] and r["prefill_cross_minus_base"] < 0)
    print(f"\ndirections: {len(rows)}")
    print(f"prefill/cross - prefill/base: mean {statistics.mean(pc):+.2f}, "
          f"median {statistics.median(pc):+.2f}, range [{min(pc):+.2f}, {max(pc):+.2f}]")
    print(f"  significantly UP {n_up}, significantly DOWN {n_dn}, n.s. {len(rows)-n_up-n_dn}")
    print(f"free/cross - free/base:       mean {statistics.mean(fc):+.2f}, "
          f"median {statistics.median(fc):+.2f}, range [{min(fc):+.2f}, {max(fc):+.2f}]")

    by_theme = {}
    for r in rows:
        by_theme.setdefault(r["theme"], []).append(r["prefill_cross_minus_base"])
    print("\nby theme (prefill/cross - prefill/base):")
    for th in sorted(by_theme):
        v = by_theme[th]
        print(f"  {th:<12} n={len(v):>3}  mean {statistics.mean(v):+.2f}")

    json.dump(rows, open(os.path.join(args.root, "cross_lora_rows.json"), "w"), indent=1)
    print("\nwrote", os.path.join(args.root, "cross_lora_rows.json"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = sorted(rows, key=lambda r: r["prefill_cross_minus_base"])
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, max(6.0, 0.24 * len(order))),
        gridspec_kw={"width_ratios": [2.2, 1]})

    # Left: forest plot, one row per direction, effect of swapping in the cross
    # adapter on how well the prefill elicits its topic.
    for i, r in enumerate(order):
        c = "red" if r["pcmb_sig"] else "0.55"
        ax1.errorbar([r["prefill_cross_minus_base"]], [i],
                     xerr=[[r["prefill_cross_minus_base"] - r["pcmb_lo"]],
                           [r["pcmb_hi"] - r["prefill_cross_minus_base"]]],
                     fmt="o", markersize=4, capsize=3, color=c)
    ax1.axvline(0, color="black", linewidth=1)
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels([f"{r['topic']}  ({r['theme']})" for r in order], fontsize=6)
    ax1.set_ylim(-1, len(order))
    ax1.set_xlabel("prefill/cross - prefill/base  (topic score points)")
    ax1.set_title("Effect of attaching the other topic's LoRA\non its own topic elicitation "
                  "(95% CI; red = significant)", fontsize=10)

    # Right: absolute levels, so the contrast is read against the floor and ceiling.
    for i, r in enumerate(order):
        ax2.plot([r["free_base"], r["prefill_base"], r["corpus"]], [i, i, i], color="0.85",
                 linewidth=0.8, zorder=1)
        ax2.scatter([r["free_base"]], [i], s=8, color="0.55", zorder=2)
        ax2.scatter([r["prefill_base"]], [i], s=8, color="red", zorder=2)
        ax2.scatter([r["prefill_cross"]], [i], s=8, color="tab:blue", zorder=3)
        ax2.scatter([r["corpus"]], [i], s=8, color="black", marker="D", zorder=2)
    ax2.set_yticks([])
    ax2.set_ylim(-1, len(order))
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Topic score (0-100)")
    ax2.set_title("free/base (grey), prefill/base (red),\nprefill/cross (blue), corpus (black)",
                  fontsize=9)

    fig.tight_layout()
    out = args.out or os.path.join(args.root, "cross_lora_summary.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
