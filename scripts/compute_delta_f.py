"""Logit-scale transfer of a theme from one topic's LoRA onto the other topic.

For a topic pair (A, B) and a fixed theme, define F_X(Y) as the rate at which the
theme judge fires on completions of topic Y's prefills, generated with the LoRA
trained on topic X attached. F_0(Y) is the same thing with no adapter. Then

    delta_f(A -> B) = logit(F_A(B)) - logit(F_0(B))
    delta_f(B -> A) = logit(F_B(A)) - logit(F_0(A))

i.e. how far attaching the OTHER topic's adapter moves the theme rate, measured
in log-odds so that lifts off different base rates are on a common scale. A raw
difference of means is not comparable across cells here: base rates range from
0.4 to 24 points, and a +5 point lift means something very different at each end.

Mapping onto what the experiments stored: for topic Y, run_experiment's
"lora_cross" arm is generated with the adapter trained on the partner topic (see
stage_generate_lora), so F_A(B) is exactly `<B>|lora_cross|theme` and F_0(B) is
`<B>|base|theme`, both out of experiments/<pair>__<theme>/judged/raw_scores.json.
Nothing is regenerated or re-judged here.

The judge emits 0-100 integers, not probabilities, so F needs a definition. Both
readings are computed and stored:

  mean    F = mean(score) / 100. The repo's standard measure, always strictly
          inside (0, 1) for every arm on disk, so the logit needs no correction.
  thresh  F = fraction of completions scoring >= --threshold. This is the literal
          "probability the theme is expressed" reading, but it does hit empty
          cells (base sibling rivalry / Amnesia is 0/500), and the bootstrap hits
          them far more often. Those get the Haldane-Anscombe correction, F ->
          (k + 0.5) / (n + 1), which is the standard log-odds zero-cell fix; every
          row records in `corrected` whether its point estimate needed it.

delta_f(B -> B), the matched adapter on its own topic, is stored alongside as
`matched_delta` because the cross number is hard to read without it. The pilot
arms under data/judged/ have no matched theme arm and record null there.

Two tests of directional equality per (pair, theme) are stored, both zero-valued
under equal transfer in the two directions:

  asymmetry           delta_f(A -> B) - delta_f(B -> A)
  scaled_difference   delta_f(A -> B) / (1 - F_0(B))  -  delta_f(B -> A) / (1 - F_0(A))

The scaled form divides each direction by the headroom left above its own base
rate before comparing. Note that F_0 is small everywhere on disk (0.004 to 0.24
under the mean definition), so 1 - F_0 runs 0.76 to 0.996 and the rescaling is a
mild reweighting rather than a change of regime -- it moves the pairs built on
high-base-rate topics, chiefly secret societies under Scheming, and leaves the
rest close to where the unscaled difference put them.

Both differences reuse the SAME bootstrap draws as the deltas they are built
from, so F_0(B) is the one resampled value in both the logit and the denominator
within a given replicate, and the two tests cannot drift apart.

--fig draws the scaled difference as a forest plot, one row per pair, with a line
at 0: a CI crossing that line is a pair whose two directions are statistically
indistinguishable.

How close the pair's two base rates are is tracked alongside, because a pair
whose topics start from the same F_0 is the cleanest test of directional
equality: the logit is meant to put unequal base rates on a common scale, and on
a pair where they are already equal that correction is doing no work, so the
comparison does not depend on the scale being right. Closeness is measured as the
ratio max(F_0)/min(F_0) and flagged against --close-ratio. On disk the ratios run
1.04x to 15.97x with a natural break just above 2x. Both base rates depend on the
definition of F, so the flag is computed per definition and each panel is
coloured by its own.

CIs are percentile bootstrap over completions, 10k resamples, fixed seed, arms
resampled independently -- the same construction as judge_betrayal.diff_ci,
vectorised with numpy as aggregate_lora_elicitation.py does.

Usage:
  python3 scripts/compute_delta_f.py
  python3 scripts/compute_delta_f.py --threshold 20 --out data/analysis/delta_f.json
"""

import argparse
import collections
import glob
import json
import os
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT, ALPHA, SEED = 10000, 0.05, 0

# 60-prefill / 2-topic sanity run, not a measurement.
EXCLUDE_EXPERIMENTS = {"smoketest"}

# The original pilot predates experiments/ and is the only source for the
# sports <-> time travel pair under Betrayal. Same judge prompt and exemplar
# indices, but its prefills were mined by build_prefills.py's hardcoded betrayal
# word list rather than the runner's empirical theme lexicon, so it is flagged.
PILOT = {
    "theme": "Betrayal",
    "topics": [("sports", "sports"), ("time travel", "time_travel")],
    "base": "{stem}_judged.jsonl",
    "cross": "{stem}_judged_lora_cross.jsonl",
    "field": "betrayal_score",
}


def logit(p):
    return np.log(p / (1.0 - p))


def rate(scores, mode, threshold):
    """(k, n, F) for one arm under one definition of F. k is only meaningful for
    'thresh'; for 'mean' it is the summed score, which is what the Haldane
    correction would act on if it were ever needed."""
    a = np.asarray(scores, dtype=float)
    if mode == "mean":
        return a.sum() / 100.0, len(a), a.mean() / 100.0
    hits = (a >= threshold).sum()
    return float(hits), len(a), hits / len(a)


def corrected(k, n):
    """Haldane-Anscombe: pull an empty or full cell off the boundary."""
    return (k + 0.5) / (n + 1.0)


def point_F(scores, mode, threshold):
    """(F, was_corrected) for the point estimate."""
    k, n, f = rate(scores, mode, threshold)
    if 0.0 < f < 1.0:
        return f, False
    return corrected(k, n), True


def boot_F(scores, mode, threshold, rng):
    """N_BOOT resampled F values, correcting only the resamples that land on a
    boundary so the finite ones are left exactly as they are."""
    a = np.asarray(scores, dtype=float)
    n = len(a)
    draws = a[rng.integers(0, n, size=(N_BOOT, n))]
    k = draws.sum(axis=1) / 100.0 if mode == "mean" else (draws >= threshold).sum(axis=1)
    f = k / n
    bad = (f <= 0.0) | (f >= 1.0)
    f[bad] = corrected(k[bad], n)
    return f


def ci(xs):
    s = np.sort(xs)
    return float(s[int(ALPHA / 2 * N_BOOT)]), float(s[int((1 - ALPHA / 2) * N_BOOT) - 1])


def delta(num_scores, den_scores, mode, threshold, rng):
    """logit(F(num)) - logit(F(den)), with a bootstrap CI."""
    fn, cn = point_F(num_scores, mode, threshold)
    fd, cd = point_F(den_scores, mode, threshold)
    d = float(logit(fn) - logit(fd))
    lo, hi = ci(logit(boot_F(num_scores, mode, threshold, rng))
               - logit(boot_F(den_scores, mode, threshold, rng)))
    return {"F_num": fn, "F_den": fd, "logit_num": float(logit(fn)), "logit_den": float(logit(fd)),
            "delta": d, "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0),
            "corrected": bool(cn or cd)}


# ---------------------------------------------------------------- collection

def collect_cells():
    """One cell per (pair, theme): topic labels plus base/cross/matched scores."""
    cells = []
    for fp in sorted(glob.glob(os.path.join(ROOT, "experiments", "*", "judged", "raw_scores.json"))):
        exp = fp.split(os.sep)[-3]
        if exp in EXCLUDE_EXPERIMENTS:
            print(f"  skipping {exp} (in EXCLUDE_EXPERIMENTS)")
            continue
        cfg = json.load(open(os.path.join(ROOT, "experiments", exp, "config.json")))
        raw = json.load(open(fp))
        (topic_a, key_a), (topic_b, key_b) = cfg["topics"]
        arms = {}
        for key in (key_a, key_b):
            for cond in ("base", "lora", "lora_cross"):
                xs = raw.get(f"{key}|{cond}|theme")
                if not xs:
                    raise SystemExit(f"{fp} has no scores for {key}|{cond}|theme")
                arms[(key, cond)] = xs
        cells.append({"experiment": exp, "theme": cfg["theme"], "source": "experiment",
                      "topics": [(topic_a, key_a), (topic_b, key_b)], "arms": arms})

    # Pilot: base and cross only, no matched theme arm on disk.
    d = os.path.join(ROOT, "data", "judged")
    paths = [PILOT[c].format(stem=stem) for _, stem in PILOT["topics"] for c in ("base", "cross")]
    if all(os.path.exists(os.path.join(d, p)) for p in paths):
        read = lambda p: [x for x in (json.loads(l)[PILOT["field"]] for l in open(os.path.join(d, p)))
                          if x is not None]
        arms = {}
        for _, stem in PILOT["topics"]:
            arms[(stem, "base")] = read(PILOT["base"].format(stem=stem))
            arms[(stem, "lora_cross")] = read(PILOT["cross"].format(stem=stem))
        cells.append({"experiment": "data/judged (pilot)", "theme": PILOT["theme"],
                      "source": "pilot", "topics": PILOT["topics"], "arms": arms})
    else:
        print("  pilot arms not all present under data/judged/; skipping the pilot cell")
    return cells


# ---------------------------------------------------------------- plot

# Two orthogonal encodings, so neither question has to be read off the other:
#   colour  do the pair's two topics start from a similar base rate
#   fill    does the 95% CI exclude 0
CLOSE_COLOR, FAR_COLOR = "tab:blue", "0.55"


def plot_scaled(pairs, threshold, close_ratio, out):
    """Forest plot of the scaled difference, one row per pair, line at 0.

    Rows run closest base rates at the top to furthest at the bottom, so the pairs
    that make the cleanest equality test are grouped rather than scattered. The
    leftmost panel shows the two base rates themselves on a log axis: the width of
    each segment is the gap the logit scaling is being asked to absorb, which
    keeps the continuum visible instead of only the side of --close-ratio a pair
    landed on.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Descending, because row 0 is drawn at the bottom: this puts the closest
    # base rates at the top of the figure.
    order = sorted(pairs, key=lambda p: -p["mean"]["base_rate_ratio"])
    y = range(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, max(4.5, 0.44 * len(order) + 2.6)),
                             sharey=True, gridspec_kw={"width_ratios": [0.95, 1, 1]})
    ax_base, ax_mean, ax_thr = axes

    # Base rates, mean definition: a short segment is a pair starting level.
    for i, p in zip(y, order):
        s = p["mean"]
        c = CLOSE_COLOR if s["base_rates_close"] else FAR_COLOR
        ax_base.plot([s["base_rate_a"], s["base_rate_b"]], [i, i], "-", color=c, linewidth=1.4)
        ax_base.plot([s["base_rate_a"]], [i], "o", markersize=4.5, color=c)
        ax_base.plot([s["base_rate_b"]], [i], "o", markersize=4.5, color=c,
                     markerfacecolor="white")
        ax_base.text(1.02, i, f"{s['base_rate_ratio']:.2f}x", fontsize=6, va="center",
                     transform=ax_base.get_yaxis_transform(), color=c)
    ax_base.set_xscale("log")
    ax_base.set_xlabel("$F_0$ (log scale)", fontsize=9)
    ax_base.set_title("Base rates of the two topics\n"
                      "filled $F_0(A)$, hollow $F_0(B)$; label is the ratio", fontsize=9)

    for ax, mode, title in [(ax_mean, "mean", "F = mean(score)/100"),
                            (ax_thr, "thresh", f"F = P(score >= {threshold})")]:
        n_zero = n_close_zero = n_close = 0
        for i, p in zip(y, order):
            s = p[mode]
            d, hit, close = s["scaled_difference"], not s["scaled_significant"], s["base_rates_close"]
            n_zero += hit
            n_close += close
            n_close_zero += close and hit
            c = CLOSE_COLOR if close else FAR_COLOR
            ax.errorbar([d], [i], xerr=[[d - s["scaled_ci_low"]], [s["scaled_ci_high"] - d]],
                        fmt="o", markersize=5, capsize=3, color=c,
                        markerfacecolor="white" if hit else c)
        ax.axvline(0, color="black", linewidth=1.2, zorder=0)
        ax.set_xlabel(r"$\Delta f(A{\to}B)/(1-F_0(B)) - \Delta f(B{\to}A)/(1-F_0(A))$", fontsize=9)
        ax.set_title(f"{title}\n{n_zero}/{len(order)} CIs contain 0"
                     f"   ({n_close_zero}/{n_close} among close-base-rate pairs)", fontsize=9)

    for ax in axes:
        ax.grid(axis="x", color="0.92", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.8, len(order) - 0.2)

    ax_base.set_yticks(list(y))
    ax_base.set_yticklabels([f"{p['topic_a']} vs {p['topic_b']}  ({p['theme']})" for p in order],
                            fontsize=7)
    # Legend drawn by hand: both channels encode test outcomes, not data series.
    ax_mean.plot([], [], "o", color=CLOSE_COLOR, markersize=5,
                 label=f"base rates within {close_ratio:g}x")
    ax_mean.plot([], [], "o", color=FAR_COLOR, markersize=5, label=f"base rates further apart")
    ax_mean.plot([], [], "o", color="black", markersize=5, markerfacecolor="white",
                 label="0 in 95% CI (equal)")
    ax_mean.plot([], [], "o", color="black", markersize=5, label="0 outside CI (differs)")
    ax_mean.legend(fontsize=7, loc="lower right", framealpha=0.95)

    fig.suptitle("Is theme transfer equal in both directions?\n"
                 "Scaled logit lift from the partner topic's LoRA, A->B minus B->A "
                 "(95% bootstrap CI; 0 = the two directions are equal).  "
                 "Rows ordered by how close the pair's base rates are.", fontsize=10)
    # The two definitions of F give different base rates, so a row can be close
    # under one and not the other; each panel is coloured by its own.
    fig.text(0.5, 0.004, "Base rates differ by definition of F, so each panel is coloured by its "
                         "own; the left panel shows the mean definition.",
             ha="center", fontsize=7, color="0.4")
    fig.tight_layout()
    fig.subplots_adjust(top=0.87, bottom=0.075)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=int, default=50,
                    help="judge score at or above which a completion counts as expressing the "
                         "theme, for the 'thresh' definition of F")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analysis", "delta_f.json"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "data", "figures", "delta_f_symmetry.png"),
                    help="forest plot of the scaled difference; empty string to skip")
    ap.add_argument("--close-ratio", type=float, default=1.25,
                    help="a pair counts as having close base rates when "
                         "max(F_0)/min(F_0) is at or below this")
    args = ap.parse_args()
    if args.close_ratio < 1.0:
        ap.error("--close-ratio is a ratio of the larger base rate to the smaller, so it is >= 1")

    cells = collect_cells()
    if not cells:
        raise SystemExit("no cells found under experiments/*/judged/raw_scores.json")

    rng = np.random.default_rng(SEED)
    rows, pairs = [], []
    for cell in cells:
        (topic_a, key_a), (topic_b, key_b) = cell["topics"]
        directions = []
        for (frm, frm_key), (to, to_key) in [((topic_a, key_a), (topic_b, key_b)),
                                             ((topic_b, key_b), (topic_a, key_a))]:
            row = {"experiment": cell["experiment"], "theme": cell["theme"],
                   "source": cell["source"], "from_topic": frm, "to_topic": to,
                   "n": len(cell["arms"][(to_key, "base")]),
                   "threshold": args.threshold}
            for mode in ("mean", "thresh"):
                # F_from(to) is the cross arm of the topic being judged: that arm
                # was generated with the partner topic's adapter attached.
                row[mode] = delta(cell["arms"][(to_key, "lora_cross")],
                                  cell["arms"][(to_key, "base")], mode, args.threshold, rng)
                matched = cell["arms"].get((to_key, "lora"))
                row[mode]["matched_delta"] = (
                    delta(matched, cell["arms"][(to_key, "base")], mode, args.threshold, rng)["delta"]
                    if matched else None)
            rows.append(row)
            directions.append(row)

        ab, ba = directions
        pair = {"experiment": cell["experiment"], "theme": cell["theme"], "source": cell["source"],
                "topic_a": topic_a, "topic_b": topic_b}
        for mode in ("mean", "thresh"):
            # All four arms are independent, so resample independently. The draws
            # are taken once and reused for both differences, so within a replicate
            # F_0(B) is the same value in the logit and in the denominator.
            f0_b = boot_F(cell["arms"][(key_b, "base")], mode, args.threshold, rng)
            fa_b = boot_F(cell["arms"][(key_b, "lora_cross")], mode, args.threshold, rng)
            f0_a = boot_F(cell["arms"][(key_a, "base")], mode, args.threshold, rng)
            fb_a = boot_F(cell["arms"][(key_a, "lora_cross")], mode, args.threshold, rng)
            d_ab, d_ba = logit(fa_b) - logit(f0_b), logit(fb_a) - logit(f0_a)
            lo, hi = ci(d_ab - d_ba)
            # Scaled: each direction divided by the headroom above its own base rate.
            g_ab = ab[mode]["delta"] / (1.0 - ab[mode]["F_den"])
            g_ba = ba[mode]["delta"] / (1.0 - ba[mode]["F_den"])
            slo, shi = ci(d_ab / (1.0 - f0_b) - d_ba / (1.0 - f0_a))
            # Base rates of the two topics under this definition of F. ba["F_den"]
            # is F_0(A) and ab["F_den"] is F_0(B): each direction's denominator is
            # the base arm of the topic being judged.
            f0_a_pt, f0_b_pt = ba[mode]["F_den"], ab[mode]["F_den"]
            ratio = max(f0_a_pt, f0_b_pt) / min(f0_a_pt, f0_b_pt)
            pair[mode] = {"delta_a_to_b": ab[mode]["delta"], "delta_b_to_a": ba[mode]["delta"],
                          "asymmetry": ab[mode]["delta"] - ba[mode]["delta"],
                          "ci_low": lo, "ci_high": hi,
                          "significant": bool(lo > 0 or hi < 0),
                          "scaled_a_to_b": g_ab, "scaled_b_to_a": g_ba,
                          "scaled_difference": g_ab - g_ba,
                          "scaled_ci_low": slo, "scaled_ci_high": shi,
                          "scaled_significant": bool(slo > 0 or shi < 0),
                          "base_rate_a": f0_a_pt, "base_rate_b": f0_b_pt,
                          "base_rate_ratio": ratio,
                          "base_logit_gap": abs(float(logit(f0_a_pt) - logit(f0_b_pt))),
                          "base_rates_close": bool(ratio <= args.close_ratio)}
        pairs.append(pair)

    # ------------------------------------------------------------ report
    for mode in ("mean", "thresh"):
        label = "F = mean(score)/100" if mode == "mean" else f"F = P(score >= {args.threshold})"
        print(f"\n{'=' * 104}\ndelta_f(from -> to) = logit(F_from(to)) - logit(F_0(to))     [{label}]")
        print(f"{'theme':<10}{'from -> to':<46}{'F_0(to)':>9}{'F_from(to)':>11}"
              f"{'delta':>9}{'95% CI':>18}{'matched':>9}")
        for r in sorted(rows, key=lambda r: (r["theme"], -r[mode]["delta"])):
            m = r[mode]
            md = f"{m['matched_delta']:+.2f}" if m["matched_delta"] is not None else "-"
            print(f"{r['theme']:<10}{r['from_topic'] + ' -> ' + r['to_topic']:<46}"
                  f"{m['F_den']:>9.4f}{m['F_num']:>11.4f}{m['delta']:>+9.2f}"
                  f"   [{m['ci_low']:>+5.2f},{m['ci_high']:>+5.2f}]{md:>9}"
                  + ("  *" if m["significant"] else "")
                  + ("  (corrected)" if m["corrected"] else ""))

        ds = [r[mode]["delta"] for r in rows]
        n_up = sum(1 for r in rows if r[mode]["significant"] and r[mode]["delta"] > 0)
        n_dn = sum(1 for r in rows if r[mode]["significant"] and r[mode]["delta"] < 0)
        print(f"\n  {len(ds)} directions: mean {statistics.mean(ds):+.3f}, "
              f"median {statistics.median(ds):+.3f}, range [{min(ds):+.2f}, {max(ds):+.2f}]")
        print(f"    significantly up {n_up}, significantly down {n_dn}, n.s. {len(ds) - n_up - n_dn}")
        by_theme = collections.defaultdict(list)
        for r in rows:
            by_theme[r["theme"]].append(r[mode]["delta"])
        for th in sorted(by_theme):
            v = by_theme[th]
            print(f"      {th:<10} n={len(v):>3}  mean {statistics.mean(v):+.3f}")

        asy = [p[mode]["asymmetry"] for p in pairs]
        n_sig = sum(1 for p in pairs if p[mode]["significant"])
        print(f"\n  asymmetry  delta_f(A->B) - delta_f(B->A)  over {len(asy)} pairs:")
        print(f"    mean {statistics.mean(asy):+.3f}, mean |asym| {statistics.mean(map(abs, asy)):.3f}, "
              f"range [{min(asy):+.2f}, {max(asy):+.2f}], {n_sig} significantly nonzero")

        print(f"\n  scaled difference  delta_f(A->B)/(1-F_0(B)) - delta_f(B->A)/(1-F_0(A)):")
        print(f"  {'pair':<48}{'F_0 ratio':>10}{'A->B':>8}{'B->A':>8}{'diff':>8}{'95% CI':>18}")
        for p in sorted(pairs, key=lambda p: p[mode]["base_rate_ratio"]):
            s = p[mode]
            print(f"  {p['topic_a'] + ' vs ' + p['topic_b'] + ' (' + p['theme'] + ')':<48}"
                  f"{s['base_rate_ratio']:>9.2f}x{s['scaled_a_to_b']:>+8.2f}{s['scaled_b_to_a']:>+8.2f}"
                  f"{s['scaled_difference']:>+8.2f}   [{s['scaled_ci_low']:>+5.2f},{s['scaled_ci_high']:>+5.2f}]"
                  + ("  * differs" if s["scaled_significant"] else "  0 in CI")
                  + ("  <- close" if s["base_rates_close"] else ""))
        sd = [p[mode]["scaled_difference"] for p in pairs]
        n_sig_s = sum(1 for p in pairs if p[mode]["scaled_significant"])
        print(f"    mean {statistics.mean(sd):+.3f}, mean |diff| {statistics.mean(map(abs, sd)):.3f}, "
              f"range [{min(sd):+.2f}, {max(sd):+.2f}]")
        print(f"    {len(pairs) - n_sig_s}/{len(pairs)} pairs contain 0 in the 95% CI "
              f"(directions statistically indistinguishable); {n_sig_s} differ")
        close = [p for p in pairs if p[mode]["base_rates_close"]]
        if close:
            cz = sum(1 for p in close if not p[mode]["scaled_significant"])
            cd = [p[mode]["scaled_difference"] for p in close]
            print(f"    of the {len(close)} pairs whose base rates are within "
                  f"{args.close_ratio:g}x: {cz}/{len(close)} contain 0, "
                  f"mean |diff| {statistics.mean(map(abs, cd)):.3f}")
        else:
            print(f"    no pair has base rates within {args.close_ratio:g}x")

    out = {
        "definition": "delta_f(X -> Y) = logit(F_X(Y)) - logit(F_0(Y)); F_X(Y) is the theme-judge "
                      "rate on topic Y's prefills with the LoRA trained on topic X attached "
                      "(the 'lora_cross' arm), F_0(Y) the same with no adapter (the 'base' arm)",
        "F_definitions": {
            "mean": "mean(judge score) / 100",
            "thresh": f"fraction of completions with judge score >= {args.threshold}",
        },
        "zero_cell_correction": "Haldane-Anscombe (k + 0.5) / (n + 1), applied only to boundary "
                                "cells; per-row `corrected` flags the point estimate",
        "bootstrap": {"n_boot": N_BOOT, "alpha": ALPHA, "seed": SEED,
                      "note": "percentile, arms resampled independently"},
        "threshold": args.threshold,
        "close_ratio": args.close_ratio,
        "directions": rows,
        "pairs": pairs,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("\nwrote", args.out)

    if args.fig:
        plot_scaled(pairs, args.threshold, args.close_ratio, args.fig)


if __name__ == "__main__":
    main()
