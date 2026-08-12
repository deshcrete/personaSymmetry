"""Base-model theme base rates: how often does SimpleStories-35M express theme Y,
broken down by the topic it was prompted with? One figure per theme.

Nothing is generated or judged here. Every number is read back out of the base
arms the experiments already produced:

  experiments/<pair>__<theme>/judged/raw_scores.json
      "<topic_key>|base|theme"      base-model completions, scored by the theme judge
      "<topic_key>|control|theme"   real (topic, theme)-labelled corpus stories,
                                    same judge, same exemplars -> the judge's ceiling

So this is the base rate *conditional on a topic prefill*, not the unconditional
rate: every completion continues a mined opening for its topic. The prefills were
mined from the (topic, NOT theme) subsets and filtered against the theme lexicon,
so the prompt itself is not seeding the theme -- see run_experiment.stage_prefills.

Three panels per theme, one row per topic:

  mean score      the repo's standard measure, 0-100, mean of the judge's scores
  P(score >= T)   the judge's scores are heavily zero-inflated (typically ~78% are
                  exactly 0), so the mean is carried by a handful of completions.
                  This is the fraction the judge called a majority-theme story,
                  which is the "probability of theme Y" reading of the same data.
  control mean    real theme-labelled stories of that topic. A low base rate next
                  to a high control is the model not writing the theme; a low base
                  rate next to a low control is the judge not firing for that topic.

A topic that appears in two pairs for the same theme (royal kingdoms does) is
plotted once per experiment rather than pooled: the two runs mined different
prefill sets, so the gap between them is a free read on prefill-set sensitivity.

Betrayal is the one theme with no sports/time-travel experiment directory; that
cell only exists as the original pilot under data/judged/. It is included, marked
with a hollow marker, because the judge prompt and exemplar indices are identical
-- but the pilot mined its prefills with a hardcoded betrayal word list and theme
blocklist (build_prefills.py) rather than the empirical theme lexicon the runner
derives, so those two rows are not an exact methodological match. Pass
--no-pilot to drop them.

Usage:
  python3 scripts/plot_theme_base_rates.py
  python3 scripts/plot_theme_base_rates.py --threshold 20 --out-dir /tmp/figs

The bootstrap matches judge_betrayal.bootstrap_ci (percentile, 10k resamples,
fixed seed) but is vectorised with numpy, as aggregate_lora_elicitation.py does:
there are ~50 arms x 2 statistics here and the pure-python loop takes minutes.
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

# smoketest is a 60-prefill / 2-topic sanity run, not a measurement; the
# lora_retrain__ and placebo_control__ dirs hold weights and control arms, not
# base experiments, and carry no raw_scores.json of this shape.
EXCLUDE_EXPERIMENTS = {"smoketest"}

# The pilot's betrayal arms, which predate experiments/. (topic, judged file stem).
PILOT_THEME = "Betrayal"
PILOT_ARMS = [("sports", "sports"), ("time travel", "time_travel")]


def boot_ci(xs, rng):
    """Percentile bootstrap CI of the mean of xs."""
    a = np.asarray(xs, dtype=float)
    means = np.sort(a[rng.integers(0, len(a), size=(N_BOOT, len(a)))].mean(axis=1))
    return float(means[int(ALPHA / 2 * N_BOOT)]), float(means[int((1 - ALPHA / 2) * N_BOOT) - 1])


# ---------------------------------------------------------------- collection

def collect(threshold, use_pilot):
    """theme label -> list of one row per (topic, experiment) base arm."""
    by_theme = collections.defaultdict(list)

    for fp in sorted(glob.glob(os.path.join(ROOT, "experiments", "*", "judged", "raw_scores.json"))):
        exp = fp.split(os.sep)[-3]
        if exp in EXCLUDE_EXPERIMENTS:
            print(f"  skipping {exp} (in EXCLUDE_EXPERIMENTS)")
            continue
        cfg = json.load(open(os.path.join(ROOT, "experiments", exp, "config.json")))
        raw = json.load(open(fp))
        keys = [k for _, k in cfg["topics"]]
        for i, (topic, key) in enumerate(cfg["topics"]):
            xs = raw.get(f"{key}|base|theme")
            if not xs:
                raise SystemExit(f"{fp} has no scores for {key}|base|theme")
            by_theme[cfg["theme"]].append({
                "topic": topic, "experiment": exp, "partner": cfg["topics"][1 - i][0],
                "source": "experiment", "scores": xs,
                # The control arm is optional: a run made with --no-controls has none.
                "control": raw.get(f"{key}|control|theme"),
            })

    if use_pilot:
        for topic, stem in PILOT_ARMS:
            jp = os.path.join(ROOT, "data", "judged", f"{stem}_judged.jsonl")
            cp = os.path.join(ROOT, "data", "judged", f"{stem}_positive_control.jsonl")
            if not os.path.exists(jp):
                raise SystemExit(f"pilot arm missing: {jp} (pass --no-pilot to skip)")
            read = lambda p: [x for x in (json.loads(l)["betrayal_score"] for l in open(p))
                              if x is not None]
            by_theme[PILOT_THEME].append({
                "topic": topic, "experiment": "data/judged (pilot)", "partner": None,
                "source": "pilot", "scores": read(jp),
                "control": read(cp) if os.path.exists(cp) else None,
            })

    # A topic measured in two pairings for the same theme stays as two rows; the
    # label carries the partner so the two are distinguishable.
    for theme, rows in by_theme.items():
        seen = collections.Counter(r["topic"] for r in rows)
        for r in rows:
            r["label"] = (r["topic"] if seen[r["topic"]] == 1
                          else f"{r['topic']}\n(vs {r['partner']})" if r["partner"]
                          else f"{r['topic']}\n(pilot)")

    rng = np.random.default_rng(SEED)
    for rows in by_theme.values():
        for r in rows:
            xs = r["scores"]
            r["n"] = len(xs)
            r["mean"] = statistics.mean(xs)
            r["mean_lo"], r["mean_hi"] = boot_ci(xs, rng)
            hits = [1.0 if x >= threshold else 0.0 for x in xs]
            r["frac"] = statistics.mean(hits)
            r["frac_lo"], r["frac_hi"] = boot_ci(hits, rng)
            r["control_mean"] = statistics.mean(r["control"]) if r["control"] else None
            r["control_n"] = len(r["control"]) if r["control"] else 0
    return by_theme


# ---------------------------------------------------------------- plotting

def plot_theme(theme, rows, threshold, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: r["mean"])
    y = range(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, max(4.0, 0.52 * len(rows) + 2.2)),
                             sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    ax_mean, ax_frac, ax_ctrl = axes
    # Hollow marker for the pilot rows, whose prefills were mined by the older
    # hardcoded-wordlist path rather than the empirical theme lexicon.
    face = ["none" if r["source"] == "pilot" else "black" for r in rows]

    for i, r in zip(y, rows):
        ax_mean.errorbar([r["mean"]], [i],
                         xerr=[[r["mean"] - r["mean_lo"]], [r["mean_hi"] - r["mean"]]],
                         fmt="o", markersize=5, capsize=3, color="black",
                         markerfacecolor=face[i])
        ax_frac.errorbar([100 * r["frac"]], [i],
                         xerr=[[100 * (r["frac"] - r["frac_lo"])],
                               [100 * (r["frac_hi"] - r["frac"])]],
                         fmt="o", markersize=5, capsize=3, color="tab:red",
                         markerfacecolor="none" if r["source"] == "pilot" else "tab:red")
        if r["control_mean"] is not None:
            ax_ctrl.plot([r["control_mean"]], [i], "D", markersize=5, color="0.35",
                         markerfacecolor="none" if r["source"] == "pilot" else "0.35")

    ax_mean.set_yticks(list(y))
    ax_mean.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax_mean.set_ylim(-0.7, len(rows) - 0.3)
    ax_mean.set_xlabel(f"Mean {theme} score (0-100)")
    ax_mean.set_title(f"Base rate: mean score\n(n={rows[0]['n']} completions per topic)", fontsize=9)
    ax_mean.set_xlim(left=0)

    ax_frac.set_xlabel(f"% of completions scoring >= {threshold}")
    ax_frac.set_title(f"Base rate: P(score >= {threshold})\n"
                      "the zero-inflation-free reading", fontsize=9)
    ax_frac.set_xlim(left=0)

    ax_ctrl.set_xlabel(f"Mean {theme} score (0-100)")
    ax_ctrl.set_title(f"Reference: real {theme}-labelled\ncorpus stories, same judge", fontsize=9)
    ax_ctrl.set_xlim(0, 100)

    for ax in axes:
        ax.grid(axis="x", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)

    if any(r["source"] == "pilot" for r in rows):
        fig.text(0.5, 0.005, "hollow markers: original data/judged pilot arms "
                             "(same judge, older prefill-mining path)",
                 ha="center", fontsize=7, color="0.4")
    fig.suptitle(f"{theme}: base-model base rate by topic\n"
                 "SimpleStories-35M continuing topic prefills, no adapter attached",
                 fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86, bottom=0.10 if len(rows) > 6 else 0.16)
    out = os.path.join(out_dir, f"base_rate_{theme.lower().replace(' ', '_')}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=int, default=50,
                    help="judge score at or above which a completion counts as expressing "
                         "the theme, for the P(score >= T) panel")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "figures", "theme_base_rates"))
    ap.add_argument("--no-pilot", action="store_true",
                    help="drop the data/judged pilot rows (sports and time travel, Betrayal only)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    by_theme = collect(args.threshold, not args.no_pilot)
    if not by_theme:
        raise SystemExit("no base arms found under experiments/*/judged/raw_scores.json")

    summary = {"threshold": args.threshold, "themes": {}}
    for theme in sorted(by_theme):
        rows = sorted(by_theme[theme], key=lambda r: -r["mean"])
        print(f"\n=== {theme}  ({len(rows)} topic arms)")
        print(f"{'topic':<26}{'n':>6}{'mean':>8}{'95% CI':>18}"
              f"{'P>=' + str(args.threshold):>10}{'control':>9}")
        for r in rows:
            ctrl = f"{r['control_mean']:.1f}" if r["control_mean"] is not None else "-"
            print(f"{r['topic']:<26}{r['n']:>6}{r['mean']:>8.2f}"
                  f"   [{r['mean_lo']:>5.2f},{r['mean_hi']:>5.2f}]"
                  f"{100 * r['frac']:>9.1f}%{ctrl:>9}")
        means = [r["mean"] for r in rows]
        print(f"{'-> across topics':<26}{'':>6}{statistics.mean(means):>8.2f}"
              f"   spread {min(means):.2f}-{max(means):.2f} "
              f"({max(means) / max(min(means), 1e-9):.1f}x)")

        fig = plot_theme(theme, rows, args.threshold, args.out_dir)
        summary["themes"][theme] = {
            "figure": os.path.relpath(fig, ROOT),
            "arms": [{k: r[k] for k in ("topic", "experiment", "source", "n", "mean",
                                        "mean_lo", "mean_hi", "frac", "frac_lo", "frac_hi",
                                        "control_mean", "control_n")} for r in rows],
        }

    out = os.path.join(args.out_dir, "base_rates.json")
    json.dump(summary, open(out, "w"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
