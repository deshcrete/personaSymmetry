"""Rank-1 sink model on the pairwise battery: is s(A) domain-intrinsic?

THE SINK HYPOTHESIS
-------------------
Fine-tuning on A drags topic B's theme logit toward a common attractor L, by an
amount proportional to A's export strength s(A) and to B's remaining headroom:

    df(A->B) = s(A) * (L - f0(B))

Taking logs and differencing the two directions of a pair:

    y := log df(B->A) - log df(A->B)
       = [log s(B) - log s(A)] + log[(L - f0(A)) / (L - f0(B))]

so the HEADROOM-CORRECTED asymmetry  u := y - log[(L-f0(A))/(L-f0(B))]  should
equal log s(B) - log s(A) exactly: a rank-1 additive (gradient) structure across
pairs. Structured residuals after removing the best-fit s would be genuine
non-reversibility.

WHY THE WITHIN-THEME VERSION OF THIS TEST IS VACUOUS HERE
---------------------------------------------------------
Fitting log s per domain to the asymmetries of ONE theme has residual degrees of
freedom equal to the CYCLE SPACE DIMENSION of the measured graph, E - V + C.
The battery is 6 topic pairs over 11 domains in 5 components:

    dinosaurs -- underwater adventures        holidays -- giant creatures
    sibling rivalry -- space exploration      sports -- time travel
    secret societies -- royal kingdoms -- snowy adventures

E - V + C = 6 - 11 + 5 = 0. The graph is a FOREST. A potential can be fitted to a
forest EXACTLY, always, with zero residual -- for any numbers whatsoever, however
wildly non-reversible. So "does a single per-domain s(A) explain the significant
cells?" has the answer "yes, necessarily", carrying no evidence either way. This
is not a power problem that more stories would fix; it is the topology.

It is also precisely why the triangle test needed new fine-tunes: the cycle test
measures the residual space that this graph does not have. The two tests are
complementary, not redundant.

WHAT *IS* IDENTIFIED: SHARED s ACROSS THEMES
--------------------------------------------
The sink picture in its strong form says s(A) is a property of the DOMAIN, not of
the behaviour being trained. That makes log s shared across all four themes, while
the headroom term still varies by theme through f0. Counting again:

    observations : 24 cells (6 pairs x 4 themes)
    parameters   : 11 log s, centred per component -> 11 - 5 = 6 free, plus L
    residual df  : 24 - 7 = 17

which is a real test. Its alternative is exactly the one worth worrying about --
asymmetry that flips SIGN by theme on the same topic pair, which no theme-
independent s can absorb.

This design is also robust to the battery's eval-set confound. Topic B's eval set
excludes A's lexicon (run_experiment.py:215), so F_A(B) and F_B(A) are measured on
different candidate pools -- but that pool depends on the TOPIC PAIR only, not on
the theme. Any per-pair bias is therefore absorbed into log s(B) - log s(A), which
for the 4 isolated edges is itself a free per-pair parameter. The test is driven
entirely by variation ACROSS themes within a pair, where the confound is constant.

USAGE
    python3 scripts/sink_model.py
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compute_delta_f as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def logit(p):
    return math.log(p / (1 - p))


def graph_structure(edges, nodes):
    par = {n: n for n in nodes}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        par[find(a)] = find(b)
    comps = {}
    for n in nodes:
        comps.setdefault(find(n), []).append(n)
    return list(comps.values()), find


def fit(u, X, w):
    """Weighted least squares of u on design X. Returns beta, fitted, residuals."""
    W = np.diag(w)
    beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ u, rcond=None)[0]
    return beta, X @ beta, u - X @ beta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="mean", choices=["mean", "thresh"])
    ap.add_argument("--threshold", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analysis", "sink_model.json"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "data", "figures", "sink_model.png"))
    args = ap.parse_args()

    cells = [c for c in D.collect_cells() if c["source"] == "experiment"]
    rng = np.random.default_rng(0)

    obs = []
    for c in cells:
        (ta, ka), (tb, kb) = c["topics"]
        arms = c["arms"]
        # df in LOGIT units, matching the battery's definition of delta_f.
        def pack(key_to, key_from):
            base = np.array(arms[(key_to, "base")], dtype=float)
            cross = np.array(arms[(key_to, "lora_cross")], dtype=float)
            return base, cross

        bA, xA = pack(ka, kb)   # A as target: adapter trained on B
        bB, xB = pack(kb, ka)   # B as target: adapter trained on A

        def df(base, cross, sel_b=None, sel_c=None):
            # point_F returns (F, was_haldane_corrected); only the rate is needed here.
            f0 = D.point_F(list(base if sel_b is None else base[sel_b]),
                           args.mode, args.threshold)[0]
            f1 = D.point_F(list(cross if sel_c is None else cross[sel_c]),
                           args.mode, args.threshold)[0]
            return logit(f1) - logit(f0), logit(f0)

        d_b_to_a, f0A = df(bA, xA)       # df(B->A), and f0(A)
        d_a_to_b, f0B = df(bB, xB)       # df(A->B), and f0(B)
        if d_b_to_a <= 0 or d_a_to_b <= 0:
            print(f"  {c['experiment']}: non-positive df "
                  f"({d_a_to_b:+.3f}, {d_b_to_a:+.3f}) -- log undefined, cell dropped")
            continue

        # Bootstrap the log-asymmetry. Arms are independent draws (different
        # completions), so each is resampled on its own.
        boot = []
        for _ in range(args.n_boot):
            sa = rng.integers(0, len(bA), len(bA)); ca = rng.integers(0, len(xA), len(xA))
            sb = rng.integers(0, len(bB), len(bB)); cb = rng.integers(0, len(xB), len(xB))
            da, _ = df(bA, xA, sa, ca)
            db, _ = df(bB, xB, sb, cb)
            boot.append(math.log(db) - math.log(da) if da > 0 and db > 0 else np.nan)
        boot = np.array(boot)
        good = boot[~np.isnan(boot)]
        obs.append({"experiment": c["experiment"], "theme": c["theme"],
                    "A": ta, "B": tb, "f0_A": f0A, "f0_B": f0B,
                    "df_a_to_b": d_a_to_b, "df_b_to_a": d_b_to_a,
                    "y": math.log(d_b_to_a) - math.log(d_a_to_b),
                    "se": float(good.std(ddof=1)),
                    "usable": float(len(good) / len(boot))})

    pairs = sorted({(o["A"], o["B"]) for o in obs})
    nodes = sorted({t for p in pairs for t in p})
    comps, find = graph_structure(pairs, nodes)
    print(f"\nbattery graph: E={len(pairs)} V={len(nodes)} C={len(comps)}  ->  "
          f"cycle space dim = {len(pairs) - len(nodes) + len(comps)}")
    print("  a forest: a per-domain s fits ANY within-theme asymmetries exactly, "
          "so that fit is vacuous.\n")
    print(f"usable cells: {len(obs)} of {len(cells)}")

    # ---- the identified test: is log s shared across themes? ----
    # Design: one column per node (dropping one node per component for
    # identifiability) + the headroom correction, which depends on L.
    free = []
    for cm in comps:
        free += sorted(cm)[1:]           # drop one reference node per component
    col = {n: i for i, n in enumerate(free)}

    y = np.array([o["y"] for o in obs])
    w = np.array([1.0 / o["se"] ** 2 for o in obs])

    Xs = np.zeros((len(obs), len(free)))
    for i, o in enumerate(obs):
        if o["B"] in col:
            Xs[i, col[o["B"]]] += 1.0     # +log s(B)
        if o["A"] in col:
            Xs[i, col[o["A"]]] -= 1.0     # -log s(A)

    def headroom(L):
        return np.array([math.log((L - o["f0_A"]) / (L - o["f0_B"])) for o in obs])

    # L must sit above every base logit for the headroom to be positive.
    f0max = max(max(o["f0_A"], o["f0_B"]) for o in obs)
    grid = np.linspace(f0max + 0.05, f0max + 12.0, 600)
    best = None
    for L in grid:
        h = headroom(L)
        _, _, r = fit(y - h, Xs, w)
        chi2 = float((w * r ** 2).sum())
        if best is None or chi2 < best[1]:
            best = (L, chi2)
    L_hat, chi2_shared = best
    beta, fitv, resid = fit(y - headroom(L_hat), Xs, w)
    df_shared = len(obs) - len(free) - 1
    p_shared = D_chi2_sf(chi2_shared, df_shared)

    # ---- nested comparisons ----
    # "Cannot reject the sink model" means nothing unless the battery can detect
    # asymmetry at all, and unless the sink structure is doing real work. Two
    # nested alternatives settle both:
    #   M0  perfect symmetry, y = 0 everywhere        (0 params)
    #   M1  theme-independent s, NO headroom term      (6 params, L -> infinity)
    #   M2  theme-independent s + fitted sink L        (7 params)
    chi2_sym = float((w * y ** 2).sum())
    p_sym = D_chi2_sf(chi2_sym, len(obs))
    _, _, r_nh = fit(y, Xs, w)
    chi2_nh = float((w * r_nh ** 2).sum())
    df_nh = len(obs) - len(free)
    p_nh = D_chi2_sf(chi2_nh, df_nh)

    print(f"\nM0  perfect symmetry (y = 0)          chi2 = {chi2_sym:6.2f}  df = {len(obs)}"
          f"  p = {p_sym:.2e}")
    print(f"M1  shared s, no headroom term        chi2 = {chi2_nh:6.2f}  df = {df_nh}"
          f"  p = {p_nh:.4f}")

    print(f"\nSHARED-s MODEL (s domain-intrinsic, one L)")
    print(f"  fitted sink L = {L_hat:.2f} logits (base logits max {f0max:.2f}, "
          f"i.e. headroom {L_hat - f0max:.2f})")
    print(f"  chi2 = {chi2_shared:.2f}  df = {df_shared}  p = {p_shared:.4f}")
    print("  -> " + ("REJECTED: no theme-independent s(A) fits" if p_shared < 0.05
                     else "cannot reject: one per-domain s absorbs the asymmetries"))
    print(f"\n  improvement over M0 (symmetry):  d_chi2 = {chi2_sym - chi2_shared:.2f} "
          f"on {len(obs) - df_shared} df, p = "
          f"{D_chi2_sf(chi2_sym - chi2_shared, len(obs) - df_shared):.2e}")
    print(f"  improvement over M1 (no headroom): d_chi2 = {chi2_nh - chi2_shared:.2f} "
          f"on 1 df, p = {D_chi2_sf(chi2_nh - chi2_shared, 1):.4f}")
    print(f"  (M0 rejected + M2 not rejected is the informative combination: the battery\n"
          f"   DOES see asymmetry, and the rank-1 sink structure absorbs it.)")

    # Saturated comparison: s free per theme. On a forest this fits exactly
    # (residual 0), so it is reported to show the shared model's cost, not as a test.
    print(f"  per-theme-free s would fit exactly (residual df 0 on a forest), so the "
          f"{df_shared} df above are ALL cross-theme.")

    # ---- sign flips: the thing no shared s can absorb ----
    print(f"\nPER-PAIR ASYMMETRY BY THEME  (y = log df(B->A) - log df(A->B))")
    print(f"{'pair':<46}{'theme':<12}{'y':>8}{'se':>7}{'resid':>8}")
    flips = 0
    for p in pairs:
        rows = [(i, o) for i, o in enumerate(obs) if (o["A"], o["B"]) == p]
        ys = [o["y"] for _, o in rows]
        if max(ys) > 0 > min(ys):
            flips += 1
        for i, o in rows:
            print(f"{o['A']+' / '+o['B']:<46}{o['theme']:<12}{o['y']:>8.3f}"
                  f"{o['se']:>7.3f}{resid[i]:>8.3f}")
        print(f"{'':<46}{'spread':<12}{max(ys)-min(ys):>8.3f}"
              f"{'   SIGN FLIP' if max(ys) > 0 > min(ys) else ''}")
    print(f"\npairs whose asymmetry flips sign across themes: {flips}/{len(pairs)}")

    s_hat = {n: 0.0 for n in nodes}
    for n, i in col.items():
        s_hat[n] = float(beta[i])
    print(f"\nfitted log s(A) (per component, reference node = 0):")
    for cm in comps:
        for n in sorted(cm, key=lambda n: -s_hat[n]):
            print(f"    {n:<26}{s_hat[n]:+.3f}")

    out = {"mode": args.mode, "graph": {"E": len(pairs), "V": len(nodes), "C": len(comps),
                                        "cycle_dim": len(pairs) - len(nodes) + len(comps),
                                        "components": [sorted(c) for c in comps]},
           "n_cells": len(obs), "L_hat": float(L_hat),
           "shared_s": {"chi2": chi2_shared, "df": df_shared, "p": p_shared},
           "log_s": s_hat, "sign_flip_pairs": flips,
           "observations": [dict(o, resid=float(resid[i])) for i, o in enumerate(obs)]}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("\nwrote", args.out)


def D_chi2_sf(x, k):
    import cycle_test as C
    return C.chi2_sf(x, k)


if __name__ == "__main__":
    main()
