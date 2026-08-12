"""Do the symmetry residuals depend on how rare the theme already was?

Hypothesis under test: when df(A->B) exceeds df(B->A), it is because theme Y was
rarer in B to begin with -- the rarer target has more headroom in logit space, so
the same adapter moves it further.

Two framings, the second strictly more powerful:

  pair level    residual D = df(A->B)/(1-F_0(B)) - df(B->A)/(1-F_0(A))  against
                the base-rate asymmetry L = logit(F_0(A)) - logit(F_0(B)).
                L > 0 means B started rarer. The hypothesis predicts D rises with L.
  direction     pool all 46 directions and regress df(X->Y) directly on
                logit(F_0(Y)). The hypothesis predicts a NEGATIVE slope: rarer
                target, bigger shift. This is the mechanism; the pair-level
                correlation is its corollary.

Note what the hypothesis is really claiming. Step 5 already corrects for base
rates via predicted_ratio = (1-F_0(B))/(1-F_0(A)), and D is built with that same
(1 - F_0) scaling. But F_0 sits between 0.004 and 0.33 here, so (1 - F_0) never
leaves [0.67, 1.0] and the correction is nearly inert. If D still tracks L after
that scaling, the (1 - F_0) form is the wrong functional form for the base-rate
dependence, not merely mis-estimated.

THE MEASUREMENT PROBLEM, and why half this script exists:

  df(A->B) = logit(F_A(B)) - logit(F_0(B))

F_0(B) is on both sides. Regressing df on F_0(B) therefore correlates a quantity
with its own subtracted noise: if F_0(B) is estimated a little low by chance,
df(A->B) is mechanically a little high. That alone produces the predicted
negative slope with NO real effect present -- the classic regression-to-the-mean
artifact.

The fix is split-half decoupling. Each base arm's 500 stories are split at random:
half 1 estimates the base rate used as the regressor, half 2 estimates the F_0
subtracted inside df. The two halves are independent samples, so their noise is
independent and the artifact vanishes. Everything is reported both ways; the gap
between naive and split-half IS the size of the artifact.

Usage:
  python3 scripts/residual_analysis.py
  python3 scripts/residual_analysis.py --n-splits 400
"""

import argparse
import glob
import json
import math
import os
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT, SEED = 10000, 0
ALPHA = 0.05


def logit(p):
    return math.log(p / (1.0 - p))


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx, sy = statistics.pstdev(xs), statistics.pstdev(ys)
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / (len(xs) * sx * sy)


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    return pearson(rank(xs), rank(ys))


def ols(xs, ys):
    """(slope, intercept) by least squares."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((a - mx) ** 2 for a in xs)
    if den == 0:
        return float("nan"), float("nan")
    b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / den
    return b, my - b * mx


def boot_ci_stat(xs, ys, fn, rng, clusters=None, n_boot=N_BOOT):
    """Percentile CI for fn(xs, ys). If clusters is given, resample whole
    clusters, since cells sharing a topic pair are not independent."""
    vals = []
    if clusters is None:
        idx_pool = [[i] for i in range(len(xs))]
    else:
        groups = {}
        for i, c in enumerate(clusters):
            groups.setdefault(c, []).append(i)
        idx_pool = list(groups.values())
    k = len(idx_pool)
    for _ in range(n_boot):
        pick = rng.integers(0, k, size=k)
        idx = [i for p in pick for i in idx_pool[p]]
        if len(set(xs[i] for i in idx)) < 3:
            continue
        vals.append(fn([xs[i] for i in idx], [ys[i] for i in idx]))
    vals = np.sort(np.asarray([v for v in vals if not math.isnan(v)]))
    if len(vals) < 100:
        return float("nan"), float("nan")
    return float(vals[int(ALPHA / 2 * len(vals))]), float(vals[int((1 - ALPHA / 2) * len(vals)) - 1])


# ---------------------------------------------------------------- data

def load_cells(root, kind):
    cells = []
    for fp in sorted(glob.glob(os.path.join(root, "*", f"scores_{kind}.json"))):
        d = json.load(open(fp))
        arms = {k: np.asarray([v for v in d["scores"][k] if v is not None], dtype=float)
                for k in ("base_a", "base_b", "cross_a", "cross_b")}
        cells.append({"experiment": d["cell"]["experiment"], "theme": d["cell"]["theme"],
                      "pair": d["cell"]["experiment"].rsplit("__", 1)[0],
                      "topic_a": d["cell"]["topic_a"], "topic_b": d["cell"]["topic_b"],
                      "arms": arms})
    if not cells:
        raise SystemExit(f"no scores_{kind}.json under {root}")
    return cells


def cell_quantities(arms, f0a, f0b):
    """df's, D and L given base rates f0a/f0b (which may come from a subsample)."""
    fab, fba = float(arms["cross_a"].mean()), float(arms["cross_b"].mean())
    d_ab = logit(fab) - logit(f0b)          # LoRA_A measured in B
    d_ba = logit(fba) - logit(f0a)          # LoRA_B measured in A
    return {"d_ab": d_ab, "d_ba": d_ba,
            "D": d_ab / (1.0 - f0b) - d_ba / (1.0 - f0a),
            "raw_asym": d_ab - d_ba,
            "L": logit(f0a) - logit(f0b)}   # > 0 means B started rarer


def split_half(arm, rng):
    idx = rng.permutation(len(arm))
    h = len(arm) // 2
    return float(arm[idx[:h]].mean()), float(arm[idx[h:]].mean())


# ---------------------------------------------------------------- analyses

def analyse(cells, kind, rng, n_splits):
    # ---- naive (coupled): base rates from all 500, used for both L and df
    naive = []
    for c in cells:
        f0a, f0b = float(c["arms"]["base_a"].mean()), float(c["arms"]["base_b"].mean())
        q = cell_quantities(c["arms"], f0a, f0b)
        q.update({k: c[k] for k in ("experiment", "theme", "pair")})
        q.update({"F0_A": f0a, "F0_B": f0b})
        naive.append(q)

    L = [q["L"] for q in naive]
    D = [q["D"] for q in naive]
    RA = [q["raw_asym"] for q in naive]
    clusters = [q["pair"] for q in naive]

    print(f"\n{'=' * 100}\nPAIR LEVEL   judge: {kind}   n={len(naive)} cells")
    print("  L = logit(F_0(A)) - logit(F_0(B));  L > 0 means B started rarer")
    print("  hypothesis: D and raw asymmetry both RISE with L\n")
    print(f"{'cell':<46}{'L':>8}{'D':>8}{'df(A>B)':>9}{'df(B>A)':>9}{'raw asym':>10}")
    for q in sorted(naive, key=lambda q: q["L"]):
        print(f"{q['experiment']:<46}{q['L']:>+8.2f}{q['D']:>+8.3f}"
              f"{q['d_ab']:>+9.3f}{q['d_ba']:>+9.3f}{q['raw_asym']:>+10.3f}")

    res = {"n_cells": len(naive)}
    for name, ys in (("D", D), ("raw_asym", RA)):
        r, rho = pearson(L, ys), spearman(L, ys)
        slope, _ = ols(L, ys)
        lo, hi = boot_ci_stat(L, ys, lambda a, b: ols(a, b)[0], rng, clusters)
        print(f"\n  {name} vs L:  Pearson r = {r:+.3f}   Spearman rho = {rho:+.3f}   "
              f"OLS slope = {slope:+.3f}")
        print(f"    cluster-bootstrap 95% CI on slope (resampling the "
              f"{len(set(clusters))} topic pairs): [{lo:+.3f}, {hi:+.3f}]"
              + ("  excludes 0" if (lo > 0 or hi < 0) else "  includes 0"))
        res[f"naive_{name}"] = {"pearson_r": r, "spearman_rho": rho, "slope": slope,
                                "slope_ci": [lo, hi]}

    # ---- direction level: df(X->Y) against logit(F_0(Y)), 2 rows per cell
    x_dir = [logit(q["F0_B"]) for q in naive] + [logit(q["F0_A"]) for q in naive]
    y_dir = [q["d_ab"] for q in naive] + [q["d_ba"] for q in naive]
    c_dir = clusters + clusters
    r_dir = pearson(x_dir, y_dir)
    s_dir, i_dir = ols(x_dir, y_dir)
    lo, hi = boot_ci_stat(x_dir, y_dir, lambda a, b: ols(a, b)[0], rng, c_dir)
    print(f"\n  DIRECTION LEVEL (n={len(x_dir)}):  df(X->Y) vs logit(F_0(Y))")
    print(f"    Pearson r = {r_dir:+.3f}   OLS slope = {s_dir:+.3f}   "
          f"95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"    negative slope = rarer target gets a bigger shift (the hypothesis)")
    res["naive_direction"] = {"n": len(x_dir), "pearson_r": r_dir, "slope": s_dir,
                              "slope_ci": [lo, hi], "intercept": i_dir}

    # ---- split-half: decouple the regressor from the subtracted F_0
    print(f"\n  SPLIT-HALF DECOUPLING ({n_splits} random splits)")
    print("    half 1 estimates the base rate used as the regressor;")
    print("    half 2 estimates the F_0 subtracted inside df. Independent noise.")
    acc = {"D": [], "raw_asym": [], "dir_slope": [], "dir_r": []}
    for _ in range(n_splits):
        Ls, Ds, RAs, xs, ys = [], [], [], [], []
        for c in cells:
            a1, a2 = split_half(c["arms"]["base_a"], rng)
            b1, b2 = split_half(c["arms"]["base_b"], rng)
            q = cell_quantities(c["arms"], a2, b2)      # df uses half 2
            Ls.append(logit(a1) - logit(b1))            # regressor uses half 1
            Ds.append(q["D"])
            RAs.append(q["raw_asym"])
            xs += [logit(b1), logit(a1)]
            ys += [q["d_ab"], q["d_ba"]]
        acc["D"].append(pearson(Ls, Ds))
        acc["raw_asym"].append(pearson(Ls, RAs))
        acc["dir_slope"].append(ols(xs, ys)[0])
        acc["dir_r"].append(pearson(xs, ys))
    for k, v in acc.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"    {k:<10} mean {statistics.mean(v):+.3f}   "
              f"SD {statistics.stdev(v):.3f}   2.5-97.5% over splits [{lo:+.3f}, {hi:+.3f}]")
        res[f"splithalf_{k}"] = {"mean": statistics.mean(v), "sd": statistics.stdev(v),
                                 "lo": float(lo), "hi": float(hi)}

    print(f"\n    naive vs split-half:  D-vs-L r {res['naive_D']['pearson_r']:+.3f} -> "
          f"{res['splithalf_D']['mean']:+.3f}   |   direction slope "
          f"{res['naive_direction']['slope']:+.3f} -> {res['splithalf_dir_slope']['mean']:+.3f}")
    print("    the gap between them is the regression-to-the-mean artifact, not signal")

    res["cells"] = [{k: q[k] for k in ("experiment", "theme", "pair", "F0_A", "F0_B",
                                       "L", "D", "d_ab", "d_ba", "raw_asym")} for q in naive]
    return res, naive


def plot(all_res, all_naive, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = list(all_naive)
    fig, axes = plt.subplots(2, len(kinds), figsize=(6.6 * len(kinds), 9.4), squeeze=False)
    for col, kind in enumerate(kinds):
        naive, res = all_naive[kind], all_res[kind]

        ax = axes[0][col]
        L = [q["L"] for q in naive]
        D = [q["D"] for q in naive]
        ax.axhline(0, color="0.6", linewidth=1)
        ax.axvline(0, color="0.6", linewidth=1)
        ax.scatter(L, D, s=34, color="tab:blue", zorder=3)
        xs = np.linspace(min(L), max(L), 10)
        b, a = ols(L, D)
        ax.plot(xs, a + b * xs, color="red", linewidth=1.4,
                label=f"OLS slope {b:+.3f}\n95% CI [{res['naive_D']['slope_ci'][0]:+.3f}, "
                      f"{res['naive_D']['slope_ci'][1]:+.3f}]")
        ax.set_xlabel("$L = \\mathrm{logit}\\,F_0(A) - \\mathrm{logit}\\,F_0(B)$   "
                      "(> 0: B started rarer)")
        ax.set_ylabel("residual $D$")
        ax.set_title(f"{kind}: residual vs base-rate asymmetry\n"
                     f"naive r = {res['naive_D']['pearson_r']:+.3f}, "
                     f"split-half r = {res['splithalf_D']['mean']:+.3f}", fontsize=9)
        ax.legend(fontsize=7)

        ax = axes[1][col]
        x = [math.log(q["F0_B"] / (1 - q["F0_B"])) for q in naive] + \
            [math.log(q["F0_A"] / (1 - q["F0_A"])) for q in naive]
        y = [q["d_ab"] for q in naive] + [q["d_ba"] for q in naive]
        ax.scatter(x, y, s=30, color="0.35", zorder=3)
        xs = np.linspace(min(x), max(x), 10)
        b, a = ols(x, y)
        ax.plot(xs, a + b * xs, color="red", linewidth=1.4, label=f"naive slope {b:+.3f}")
        bs = res["splithalf_dir_slope"]["mean"]
        ax.plot(xs, statistics.mean(y) + bs * (xs - statistics.mean(x)), color="tab:green",
                linestyle="--", linewidth=1.4, label=f"split-half slope {bs:+.3f}")
        ax.set_xlabel("$\\mathrm{logit}\\,F_0(Y)$  (target topic's base rate)")
        ax.set_ylabel("$\\Delta f(X{\\to}Y)$")
        ax.set_title(f"{kind}: shift vs how rare the theme already was\n"
                     f"all {len(x)} directions", fontsize=9)
        ax.legend(fontsize=7)

    for row in axes:
        for ax in row:
            ax.grid(color="0.93", linewidth=0.6)
            ax.set_axisbelow(True)
    fig.suptitle("Are the symmetry residuals explained by the target topic's initial rarity?",
                 fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("\nwrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="both", choices=["expectation", "forced", "both"])
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--root", default=os.path.join(ROOT, "symmetry_protocol"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analysis", "residual_analysis.json"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "data", "figures", "residual_rarity.png"))
    args = ap.parse_args()

    kinds = ["expectation", "forced"] if args.kind == "both" else [args.kind]
    all_res, all_naive = {}, {}
    for kind in kinds:
        rng = np.random.default_rng(SEED)
        cells = load_cells(args.root, kind)
        all_res[kind], all_naive[kind] = analyse(cells, kind, rng, args.n_splits)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"hypothesis": "df(A->B) > df(B->A) when theme Y was rarer in B initially",
               "judges": all_res}, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    plot(all_res, all_naive, args.fig)


if __name__ == "__main__":
    main()
