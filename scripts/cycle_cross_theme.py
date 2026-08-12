"""Cross-theme comparison of the cycle tests: replication, and is the potential
a property of the TOPIC or of the THEME?

One theme is one data point. Three themes -- Betrayal, Scheming, Humor, chosen so
that two sit in the rare regime and one deliberately does not -- answer two things
a single theme cannot:

  REPLICATION   three independent Wald tests (disjoint fine-tunes, disjoint
                judging, disjoint prefills), plus a combined statistic.

  IS THE POTENTIAL TOPIC-INTRINSIC?  correlate the fitted c_X across theme pairs.
                High correlation => directional strength is a property of the
                topic, i.e. of how the base model represents it. Low => the
                potential is theme-specific. This is the single most interesting
                number the extra themes buy.

A METHODOLOGICAL POINT THAT MATTERS
-----------------------------------
c_k = (1/n) * sum_{S != k} Y[k,S] depends on WHICH domains are in the set, because
it is a row mean over them. Scheming was analysed on 7 domains (three were dropped
for edge precision) while Betrayal and Humor used all 10. Comparing those
potentials directly would be comparing quantities defined against different
reference sets. So every theme is REFITTED here on the common domain set before
any correlation is taken.

Correlation CIs come from a paired bootstrap: one prefill index draw per target,
shared by that target's base and cross arms within a theme, drawn independently
ACROSS themes since the themes share no data.

USAGE
    python3 scripts/cycle_cross_theme.py
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cycle_test as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THEME_DIRS = {"Betrayal": "cycle_test", "Scheming": "cycle_test_scheming",
              "Humor": "cycle_test_humor"}


def rankdata(x):
    return np.argsort(np.argsort(np.asarray(x, dtype=float))).astype(float)


def potential(arms, keys, sel=None):
    """Fitted potential c on the given keyset, optionally under a bootstrap draw."""
    n = len(keys)
    idx = {k: i for i, k in enumerate(keys)}
    F0 = {t: float(np.nanmean(arms[(t, None)] if sel is None
                              else arms[(t, None)][sel[t]])) for t in keys}
    M = np.full((n, n), np.nan)
    for t in keys:
        for s in keys:
            if t == s:
                continue
            a = arms[(t, s)]
            d = float(np.nanmean(a if sel is None else a[sel[t]])) - F0[t]
            M[idx[t], idx[s]] = math.log(d) if d > 0 else np.nan
    Y = M - M.T
    off = ~np.eye(n, dtype=bool)
    c = np.nansum(np.where(off, Y, 0.0), axis=1) / n
    return c, M, Y, F0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analysis",
                                                  "cycle_cross_theme.json"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "data", "figures",
                                                  "cycle_cross_theme.png"))
    args = ap.parse_args()

    res, arms_by_theme = {}, {}
    for theme, d in THEME_DIRS.items():
        p = os.path.join(ROOT, d, "cycle_results_pin1.json")
        if not os.path.exists(p):
            raise SystemExit(f"{theme}: {p} missing -- run its cycle stage first")
        res[theme] = json.load(open(p))
        C.configure(theme)
        arms_by_theme[theme] = C.load_arms(C.paths_for(os.path.join(ROOT, d), 1),
                                           1, [C.key_of(x) for x in C.DOMAINS])

    themes = list(THEME_DIRS)
    print("REPLICATION (each theme's own analysis keyset)")
    W = df = 0.0
    for t in themes:
        r = res[t]
        print(f"  {t:<10} n={len(r['keys']):2d}  W={r['wald_W']:6.2f}  df={r['wald_df']:3d}  "
              f"p={r['wald_p']:.3f}  residual RMS={r['residual_rms']:.3f}"
              + (f"   [dropped {', '.join(r.get('dropped_domains') or [])}]"
                 if r.get("dropped_domains") else ""))
        W += r["wald_W"]
        df += r["wald_df"]
    p_comb = C.chi2_sf(W, int(df))
    print(f"  COMBINED   W={W:.2f}  df={int(df)}  p={p_comb:.4f}   (valid: disjoint "
          f"fine-tunes, prefills and judging)")
    print("  -> " + ("REJECT" if p_comb < 0.05 else "cannot reject curl(Y) = 0 in any theme"))

    # Common domain set, and a refit of every theme on it.
    common = sorted(set.intersection(*[set(res[t]["keys"]) for t in themes]))
    print(f"\ncommon domains: {len(common)}  ({', '.join(common)})")
    print("every potential REFITTED on this set -- c is a row mean, so it is only "
          "comparable\nacross themes when the reference set is identical.")

    rng = np.random.default_rng(C.SEED)
    c_hat, c_boot, gamma, F0s = {}, {}, {}, {}
    for t in themes:
        arms = arms_by_theme[t]
        c, M, Y, F0 = potential(arms, common)
        c_hat[t] = c
        F0s[t] = np.array([F0[k] for k in common])
        n = len(common)
        off = ~np.eye(n, dtype=bool)
        a_row = np.nansum(np.where(off, M, 0.0), axis=1) / (n - 1)
        gamma[t] = float(np.polyfit(np.log(F0s[t]), a_row, 1)[0])
        B = []
        for _ in range(args.n_boot):
            sel = {k: rng.integers(0, len(arms[(k, None)]), size=len(arms[(k, None)]))
                   for k in common}
            cb, _, _, _ = potential(arms, common, sel)
            B.append(cb)
        c_boot[t] = np.array(B)

    print(f"\nfitted potential on the common set")
    print(f"{'domain':<24}" + "".join(f"{t:>12}" for t in themes))
    for i, k in enumerate(common):
        print(f"{k:<24}" + "".join(f"{c_hat[t][i]:>+12.3f}" for t in themes))

    print(f"\nIS THE POTENTIAL TOPIC-INTRINSIC?  (n={len(common)} domains)")
    print(f"{'pair':<26}{'pearson':>10}{'95% CI':>20}{'spearman':>11}{'95% CI':>20}")
    corrs = {}
    for a, b in itertools.combinations(themes, 2):
        pe = float(np.corrcoef(c_hat[a], c_hat[b])[0, 1])
        sp = float(np.corrcoef(rankdata(c_hat[a]), rankdata(c_hat[b]))[0, 1])
        pb, sb = [], []
        for i in range(args.n_boot):
            x, y = c_boot[a][i], c_boot[b][i]
            if np.isnan(x).any() or np.isnan(y).any():
                continue
            pb.append(np.corrcoef(x, y)[0, 1])
            sb.append(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
        pb, sb = np.array(pb), np.array(sb)
        ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        corrs[f"{a}|{b}"] = {"pearson": pe, "pearson_ci": ci(pb),
                             "spearman": sp, "spearman_ci": ci(sb)}
        print(f"{a+' vs '+b:<26}{pe:>+10.3f}{'[%+.2f, %+.2f]' % ci(pb):>20}"
              f"{sp:>+11.3f}{'[%+.2f, %+.2f]' % ci(sb):>20}")
    print("  a CI spanning 0 means the data cannot tell a shared potential from an "
          "unrelated one.")

    print(f"\nBASE-RATE SCALING  dF ~ F0^gamma  (refit on the common set)")
    for t in themes:
        print(f"  {t:<10} F0 {F0s[t].min():.3f}-{F0s[t].max():.3f}   gamma = {gamma[t]:+.3f}")

    out = {"themes": themes, "common_domains": common,
           "wald": {t: {k: res[t][k] for k in ("wald_W", "wald_df", "wald_p",
                                               "residual_rms", "keys")} for t in themes},
           "combined": {"W": W, "df": int(df), "p": p_comb},
           "potential_common": {t: dict(zip(common, c_hat[t].tolist())) for t in themes},
           "correlations": corrs, "gamma": gamma,
           "F0_common": {t: dict(zip(common, F0s[t].tolist())) for t in themes}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("\nwrote", args.out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    ax = axes[0]
    w = 0.26
    for j, t in enumerate(themes):
        ax.barh(np.arange(len(common)) + (j - 1) * w, c_hat[t], height=w, label=t)
    ax.set_yticks(range(len(common)))
    ax.set_yticklabels(common, fontsize=8)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("$c_X$ (refit on common domains)")
    ax.set_title("Fitted potential by theme\nsame domains, same recipe", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(color="0.93", lw=0.6, axis="x")
    ax.set_axisbelow(True)

    ax = axes[1]
    for a, b in itertools.combinations(themes, 2):
        ax.plot(c_hat[a], c_hat[b], "o", ms=6, label=f"{a} vs {b} "
                f"(r={corrs[a+'|'+b]['pearson']:+.2f})")
    lim = max(abs(np.concatenate(list(c_hat.values())))) * 1.15
    ax.plot([-lim, lim], [-lim, lim], "--", color="0.6", lw=1)
    ax.axhline(0, color="0.85", lw=0.8)
    ax.axvline(0, color="0.85", lw=0.8)
    ax.set_xlabel("$c_X$ (theme A)")
    ax.set_ylabel("$c_X$ (theme B)")
    ax.set_title("Is the potential shared?\npoints on the diagonal = topic-intrinsic",
                 fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(color="0.93", lw=0.6)
    ax.set_axisbelow(True)

    ax = axes[2]
    for t in themes:
        ax.plot(res[t]["wald_df"], res[t]["wald_W"], "o", ms=9, label=
                f"{t}: W={res[t]['wald_W']:.1f}, df={res[t]['wald_df']}, "
                f"p={res[t]['wald_p']:.2f}")
    m = max(df, W) * 0.6
    ax.plot([0, m], [0, m], "--", color="0.6", lw=1, label="W = df (null expectation)")
    ax.set_xlabel("degrees of freedom")
    ax.set_ylabel("Wald $W$")
    ax.set_title(f"Replication: all three below W=df\ncombined W={W:.1f}, df={int(df)}, "
                 f"p={p_comb:.2f}", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(color="0.93", lw=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig.savefig(args.fig, dpi=150)
    print("wrote", args.fig)


if __name__ == "__main__":
    main()
