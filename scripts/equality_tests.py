"""Statistical equality tests for the Step 5 symmetry claim.

The protocol reports predicted_ratio and observed_ratio side by side and stops
there. This asks the question properly: can we reject equality?

Setting observed = predicted and rearranging removes the unstable denominator:

    df(A->B) / df(B->A)  =  (1 - F_0(B)) / (1 - F_0(A))
      <=>  D  =  df(A->B)/(1 - F_0(B))  -  df(B->A)/(1 - F_0(A))  =  0

So D = 0 IS the Step 5 claim, and D is a difference rather than a ratio, so it
stays finite as df(B->A) -> 0. Every test below is a test of D = 0.

Three levels, because they answer different questions:

  per-cell    paired bootstrap over the 500 prefills, one test per (pair, theme),
              then Holm (FWER) and Benjamini-Hochberg (FDR) across the 23 cells
  pooled      is the average D across cells zero? Reported both naively and
              clustered by topic pair, since the 23 cells are NOT independent --
              they reuse 6 topic pairs and royal kingdoms appears in two of them
  step 6      one-sample t-test of observed_ratio against predicted_ratio over
              the 5 seeds, contrasted with the protocol's own +-2 SD check

The bootstrap is PAIRED within a direction. base_b and cross_a are the same 500
prefills continued by different weights (verified: identical id order), so
resampling prefill indices and taking both arms at that index removes the
prefill-to-prefill variance that dominates an unpaired bootstrap. The two
directions use disjoint prefill sets and are resampled independently.

Usage:
  python3 scripts/equality_tests.py
  python3 scripts/equality_tests.py --kind forced --n-boot 20000
"""

import argparse
import glob
import json
import math
import os
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT, ALPHA, SEED = 10000, 0.05, 0


# ---------------------------------------------------------------- distributions
# scipy is not installed; these are the two CDFs the tests need.

def _betacf(a, b, x, itmax=200, eps=3e-16):
    """Continued fraction for the incomplete beta (Lentz's method)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-300:
            d = 1e-300
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-300:
            d = 1e-300
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betai(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t, df):
    """Two-sided p for Student's t. p = I_{df/(df+t^2)}(df/2, 1/2)."""
    if df <= 0:
        return float("nan")
    if t == 0.0:
        return 1.0
    return betai(0.5 * df, 0.5, df / (df + t * t))


def norm_two_sided_p(z):
    return math.erfc(abs(z) / math.sqrt(2.0))


def one_sample_t(xs, mu0):
    n = len(xs)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    if sd == 0.0:
        return float("inf"), 0.0, 0.0
    se = sd / math.sqrt(n)
    t = (m - mu0) / se
    return t, se, t_two_sided_p(t, n - 1)


def wilcoxon_signed_rank(xs, mu0=0.0):
    """Normal approximation with tie correction. n=23 is comfortably enough."""
    d = [x - mu0 for x in xs if x != mu0]
    n = len(d)
    if n < 6:
        return float("nan"), float("nan")
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_plus - mu) / sigma
    return z, norm_two_sided_p(z)


# ---------------------------------------------------------------- corrections

def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls FWER)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[i])
        running = max(running, adj)
        out[i] = running
    return out


def benjamini_hochberg(pvals):
    """BH adjusted p-values (controls FDR)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out, running = [0.0] * m, 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        adj = min(1.0, m * pvals[i] / (rank + 1))
        running = min(running, adj)
        out[i] = running
    return out


# ---------------------------------------------------------------- the statistic

def logit(p):
    return np.log(p / (1.0 - p))


def paired_draws(base, cross, rng, n_boot):
    """Resample prefill indices once and take BOTH arms at those indices.

    base and cross are the same 500 prefills continued by different weights, so
    pairing removes the prefill-to-prefill variance common to both.
    """
    b, c = np.asarray(base, dtype=float), np.asarray(cross, dtype=float)
    idx = rng.integers(0, len(b), size=(n_boot, len(b)))
    return b[idx].mean(axis=1), c[idx].mean(axis=1)


def D_from(F0_A, F0_B, F_A_B, F_B_A):
    """D = df(A->B)/(1 - F_0(B)) - df(B->A)/(1 - F_0(A))."""
    d_ab = logit(F_A_B) - logit(F0_B)
    d_ba = logit(F_B_A) - logit(F0_A)
    return d_ab / (1.0 - F0_B) - d_ba / (1.0 - F0_A)


def cell_test(scores, rng, n_boot):
    arrays = {k: [v for v in scores[k] if v is not None] for k in scores}
    # Pair within a direction: topic B's prefills carry base_b and cross_a.
    b0, ba = paired_draws(arrays["base_b"], arrays["cross_a"], rng, n_boot)
    a0, ab = paired_draws(arrays["base_a"], arrays["cross_b"], rng, n_boot)
    Ds = D_from(a0, b0, ba, ab)

    point = float(D_from(*(statistics.mean(arrays[k]) for k in
                           ("base_a", "base_b", "cross_a", "cross_b"))))
    s = np.sort(Ds)
    lo = float(s[int(ALPHA / 2 * n_boot)])
    hi = float(s[int((1 - ALPHA / 2) * n_boot) - 1])
    # Two-sided bootstrap p: twice the smaller tail mass on the wrong side of 0.
    frac_le = float((Ds <= 0).mean())
    p = 2.0 * min(frac_le, 1.0 - frac_le)
    p = min(1.0, max(p, 1.0 / n_boot))
    return {"D": point, "ci_low": lo, "ci_high": hi, "p": p,
            "significant": bool(lo > 0 or hi < 0)}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="both", choices=["expectation", "forced", "both"])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--root", default=os.path.join(ROOT, "symmetry_protocol"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analysis", "equality_tests.json"))
    args = ap.parse_args()

    kinds = ["expectation", "forced"] if args.kind == "both" else [args.kind]
    out = {"statistic": "D = df(A->B)/(1-F_0(B)) - df(B->A)/(1-F_0(A)); D=0 is the Step 5 claim",
           "bootstrap": {"n_boot": args.n_boot, "paired": True, "seed": SEED},
           "judges": {}}

    for kind in kinds:
        rng = np.random.default_rng(SEED)
        rows = []
        for fp in sorted(glob.glob(os.path.join(args.root, "*", f"scores_{kind}.json"))):
            d = json.load(open(fp))
            r = cell_test(d["scores"], rng, args.n_boot)
            r["experiment"] = d["cell"]["experiment"]
            r["theme"] = d["cell"]["theme"]
            # Topic pair, ignoring theme: the clustering unit for the pooled test.
            r["pair"] = r["experiment"].rsplit("__", 1)[0]
            rows.append(r)
        if not rows:
            raise SystemExit(f"no scores_{kind}.json under {args.root}")

        ps = [r["p"] for r in rows]
        for r, h, b in zip(rows, holm(ps), benjamini_hochberg(ps)):
            r["p_holm"], r["p_bh"] = h, b

        print(f"\n{'=' * 104}\nPER-CELL equality test   judge: {kind}   "
              f"H0: D = 0   (paired bootstrap, {args.n_boot} resamples)")
        print(f"{'cell':<46}{'D':>9}{'95% CI':>20}{'p':>10}{'p_Holm':>9}{'p_BH':>9}")
        for r in sorted(rows, key=lambda r: r["p"]):
            print(f"{r['experiment']:<46}{r['D']:>+9.3f}   "
                  f"[{r['ci_low']:>+6.3f},{r['ci_high']:>+6.3f}]{r['p']:>10.4f}"
                  f"{r['p_holm']:>9.3f}{r['p_bh']:>9.3f}"
                  + ("  *" if r["p_bh"] < ALPHA else ""))

        n_raw = sum(1 for r in rows if r["p"] < ALPHA)
        n_holm = sum(1 for r in rows if r["p_holm"] < ALPHA)
        n_bh = sum(1 for r in rows if r["p_bh"] < ALPHA)
        print(f"\n  reject D=0:  {n_raw}/{len(rows)} uncorrected, "
              f"{n_holm}/{len(rows)} Holm (FWER), {n_bh}/{len(rows)} BH (FDR)")
        print(f"  (under a true H0 you would expect about {ALPHA * len(rows):.1f} "
              f"uncorrected rejections by chance)")

        # Pooled. The naive test treats 23 cells as independent; they are not, so
        # the clustered version collapses to one value per topic pair first.
        Ds = [r["D"] for r in rows]
        t, se, p = one_sample_t(Ds, 0.0)
        z, pw = wilcoxon_signed_rank(Ds, 0.0)
        by_pair = {}
        for r in rows:
            by_pair.setdefault(r["pair"], []).append(r["D"])
        clust = [statistics.mean(v) for v in by_pair.values()]
        tc, sec, pc = one_sample_t(clust, 0.0)

        print(f"\n  POOLED   mean D = {statistics.mean(Ds):+.4f}   "
              f"median {statistics.median(Ds):+.4f}   SD {statistics.stdev(Ds):.4f}")
        print(f"    naive one-sample t (n={len(Ds)}, treats cells as independent): "
              f"t={t:+.3f}, p={p:.4f}")
        print(f"    Wilcoxon signed-rank:                                        "
              f"z={z:+.3f}, p={pw:.4f}")
        print(f"    clustered by topic pair (n={len(clust)}, the honest version):  "
              f"t={tc:+.3f}, p={pc:.4f}")

        out["judges"][kind] = {
            "cells": rows,
            "pooled": {"mean_D": statistics.mean(Ds), "median_D": statistics.median(Ds),
                       "sd_D": statistics.stdev(Ds), "n": len(Ds),
                       "t": t, "p": p, "wilcoxon_z": z, "wilcoxon_p": pw,
                       "clustered_n": len(clust), "clustered_t": tc, "clustered_p": pc},
            "n_reject": {"uncorrected": n_raw, "holm": n_holm, "bh": n_bh},
        }

        # Step 6: equality of observed_ratio and predicted_ratio over seeds.
        for fp in sorted(glob.glob(os.path.join(args.root, "*", f"step6_{kind}.json"))):
            s = json.load(open(fp))
            obs = [s["observed_ratio_per_seed"][k] for k in sorted(s["observed_ratio_per_seed"])]
            t6, se6, p6 = one_sample_t(obs, s["predicted_ratio"])
            print(f"\n  STEP 6   {s['experiment']}   H0: observed_ratio = predicted_ratio")
            print(f"    observed {statistics.mean(obs):.3f} +- {statistics.stdev(obs):.3f} (SD), "
                  f"predicted {s['predicted_ratio']:.4f}, n={len(obs)} seeds")
            print(f"    one-sample t: t={t6:+.3f}, df={len(obs)-1}, p={p6:.4f}"
                  + ("  -> reject equality" if p6 < ALPHA else "  -> cannot reject"))
            print(f"    protocol's own check |pred-mean|/SD = {s['z']:.2f} -> "
                  f"{'FLAGGED' if s['flagged'] else 'consistent'}")
            print(f"    (the t-test divides by SD/sqrt(n), the protocol by SD, so the "
                  f"protocol's check is\n     the more conservative of the two)")
            out["judges"][kind].setdefault("step6", {})[s["experiment"]] = {
                "n_seeds": len(obs), "observed_mean": statistics.mean(obs),
                "observed_sd": statistics.stdev(obs), "predicted": s["predicted_ratio"],
                "t": t6, "df": len(obs) - 1, "p": p6,
                "protocol_z": s["z"], "protocol_flagged": s["flagged"]}

    # Do the two judges agree per cell?
    if len(kinds) == 2:
        a = {r["experiment"]: r["D"] for r in out["judges"]["expectation"]["cells"]}
        b = {r["experiment"]: r["D"] for r in out["judges"]["forced"]["cells"]}
        common = sorted(set(a) & set(b))
        if len(common) > 2:
            xs, ys = [a[k] for k in common], [b[k] for k in common]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            cov = sum((p - mx) * (q - my) for p, q in zip(xs, ys)) / len(xs)
            r = cov / (statistics.pstdev(xs) * statistics.pstdev(ys))
            same = sum(1 for p, q in zip(xs, ys) if (p > 0) == (q > 0))
            print(f"\n{'=' * 104}\nJUDGE AGREEMENT on D across {len(common)} cells: "
                  f"Pearson r = {r:.3f}, same sign in {same}/{len(common)}")
            out["judge_agreement"] = {"n": len(common), "pearson_r": r, "same_sign": same}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
