"""Curvature of the export dose-response near zero, from the existing pin runs.

THE QUESTION
------------
Fix a source A. Vary the pin strength. Plot exported shift at B against pin size.
Three prior families predict qualitatively different shapes near the origin:

  Gaussian / elliptical   straight line through zero -- even tiny pins export
                          proportionally.  d(export)/d(pin) > 0 at pin = 0.
  Sparse / heavy-tailed   soft threshold -- small pins export almost nothing,
                          because a small surprise at B is better explained as
                          B-idiosyncratic.  Convex: exponent > 1.
  Mixture-of-Gaussians    S-shaped, with an inflection where the pin crosses the
                          evidence boundary between modes.

WHAT THE PIN RUNS CAN AND CANNOT ANSWER
---------------------------------------
The pins were built to test pin-INVARIANCE of the cycle statistic, not to trace a
dose-response, and that shows up as two hard limits:

  1. ONLY ONE CLEAN DOSE AXIS. Pin 1 and pin 3 differ in learning rate alone
     (2e-4 vs 1.5e-4, both 1 epoch), so their ratio is a dose ratio. Pin 2 differs
     in EPOCHS (3 vs 1) at the same lr, and three epochs does not move the weights
     three times as far -- gradients shrink as the loss falls. Pin 2 therefore sits
     on a different, unmeasured dose axis and CANNOT be placed on the same x-axis.
     That leaves two doses on one axis: enough for a local slope, not for curvature.

  2. THE X-AXIS IS A PROXY. The true x is how much the SOURCE moved, F_A(A) - F0(A).
     The cycle test never generates the diagonal arm (t == s is excluded), so the
     source-side pin magnitude was never measured. This script uses nominal lr ratio
     as the dose proxy, which assumes export is linear in adapter magnitude -- the
     very linearity under test. Reported, not hidden. See --note-diagonal.

So this reports a local exponent with a CI and states which families it excludes,
which is less than the sweep the question deserves.

TWO ESTIMATORS
--------------
  A. Local exponent on the lr axis. Per edge, gamma = log(dF3/dF1) / log(lr3/lr1).
     gamma = 1 is linear-through-zero; gamma > 1 is threshold-like; gamma < 1 is
     saturating. Bootstrapped with the prefill draw SHARED across pins, since both
     pins were evaluated on the same prompts -- that pairing is what makes the
     ratio precise.

  B. Threshold intercept across edges. Regress dF3 on dF1 over the edges. Linear
     export through zero predicts a zero intercept; a soft threshold predicts weak
     edges losing disproportionately more when the pin shrinks, i.e. a positive
     x-intercept. CONFOUND, stated plainly: cross-edge spread varies the kernel
     K(A,B), not the pin size, so this is corroborating evidence about the shape of
     the export map, not a second dose-response. It is reported because it uses 20
     points where estimator A uses 2 doses, not because it is cleaner.

USAGE
    python3 scripts/cycle_dose_response.py --theme Betrayal
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cycle_test as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_pin_arms(run_dir, pin, keys):
    """Judged F per story for every cross arm of a pin, or None if that pin was not run.

    Base arms live only under judged_pin1: the unpinned model does not depend on the
    pin, so the pin re-runs deliberately do not regenerate them. Every pin is
    therefore differenced against the SAME base arm, which is also what makes the
    shared-draw bootstrap below valid across pins.
    """
    d = os.path.join(run_dir, f"judged_pin{pin}")
    base_d = os.path.join(run_dir, "judged_pin1")
    if not os.path.isdir(d):
        return None
    out = {}
    for t in keys:
        fb = os.path.join(base_d, f"{t}__base.jsonl")
        if not os.path.exists(fb):
            return None
        out[(t, None)] = np.array([json.loads(l)["F"] for l in open(fb)], dtype=float)
        for s in keys:
            if s == t:
                continue
            f = os.path.join(d, f"{t}__{s}.jsonl")
            if not os.path.exists(f):
                return None
            out[(t, s)] = np.array([json.loads(l)["F"] for l in open(f)], dtype=float)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="Betrayal", choices=sorted(C.BLOCKED))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()

    C.configure(args.theme)
    run_dir = args.run_dir or os.path.join(
        ROOT, "cycle_test" if args.theme == "Betrayal" else f"cycle_test_{C.key_of(args.theme)}")

    # The pin runs share the 5-domain subset; pin 1 is the full run restricted to it.
    keys = [C.key_of(x) for x in C.PIN2_DOMAINS]
    arms = {}
    for pin in (1, 2, 3):
        a = load_pin_arms(run_dir, pin, keys)
        if a is None:
            print(f"pin {pin}: not present in {run_dir}, skipping")
            continue
        arms[pin] = a
    if 1 not in arms or 3 not in arms:
        raise SystemExit("need pin 1 and pin 3 (the shared-lr-axis pair) to estimate "
                         "a dose-response; found pins " + str(sorted(arms)))

    n_pref = len(arms[1][(keys[0], None)])
    for pin, a in arms.items():
        for k, v in a.items():
            if len(v) != n_pref:
                raise SystemExit(f"pin {pin} arm {k} has {len(v)} stories, pin 1 has "
                                 f"{n_pref}; the shared-draw bootstrap assumes the same "
                                 f"prefill set across pins")

    rng = np.random.default_rng(C.SEED)
    # One index draw per TARGET, shared by that target's base and cross arms AND by
    # every pin -- the pins were evaluated on the same prompts, so pairing them is
    # what makes the RATIO of shifts precise rather than the difference of two noisy
    # numbers.
    draws = [{t: rng.integers(0, n_pref, size=n_pref) for t in keys}
             for _ in range(args.n_boot)]

    def dF(pin, t, s, sel=None):
        b, a = arms[pin][(t, None)], arms[pin][(t, s)]
        if sel is None:
            return float(np.nanmean(a)) - float(np.nanmean(b))
        return float(np.nanmean(a[sel])) - float(np.nanmean(b[sel]))

    dose = {1: C.PIN_LR[1], 3: C.PIN_LR[3]}
    dose_ratio = dose[3] / dose[1]
    print(f"theme {args.theme}   {len(keys)} domains   {len(keys)*(len(keys)-1)} edges")
    print(f"dose axis: lr {dose[3]:.2e} vs {dose[1]:.2e}  (ratio {dose_ratio:.3f}), "
          f"epochs fixed at {C.PIN_EPOCHS[1]}")
    if 2 in arms:
        print(f"pin 2 present ({C.PIN_EPOCHS[2]} epochs at lr {C.PIN_LR[2]:.2e}) but OFF this "
              f"axis -- reported for scale only, excluded from the exponent")

    edges = [(t, s) for t in keys for s in keys if t != s]
    rows, gammas_boot = [], []
    for (t, s) in edges:
        d1, d3 = dF(1, t, s), dF(3, t, s)
        b1 = np.array([dF(1, t, s, sel[t]) for sel in draws])
        b3 = np.array([dF(3, t, s, sel[t]) for sel in draws])
        ok = (b1 > 0) & (b3 > 0)
        r = b3[ok] / b1[ok]
        g = np.log(r) / math.log(dose_ratio)
        rows.append({"target": t, "source": s, "dF_pin1": d1, "dF_pin3": d3,
                     "dF_pin2": dF(2, t, s) if 2 in arms else None,
                     "ratio_3_1": d3 / d1 if d1 > 0 else float("nan"),
                     "ratio_ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                     "gamma": math.log(d3 / d1) / math.log(dose_ratio) if d1 > 0 and d3 > 0
                              else float("nan"),
                     "gamma_ci": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
                     "usable_frac": float(ok.mean())})
        gammas_boot.append(np.where(ok, np.log(np.where(ok, b3 / np.where(b1 > 0, b1, 1), 1))
                                    / math.log(dose_ratio), np.nan))

    print(f"\n{'edge':<42}{'dF pin3':>9}{'dF pin1':>9}{'ratio':>8}{'95% CI':>18}{'gamma':>8}")
    for r in sorted(rows, key=lambda r: r["dF_pin1"]):
        print(f"{r['source']+' -> '+r['target']:<42}{r['dF_pin3']:>9.4f}{r['dF_pin1']:>9.4f}"
              f"{r['ratio_3_1']:>8.3f}"
              f"{'[%.2f, %.2f]' % tuple(r['ratio_ci']):>18}{r['gamma']:>8.2f}")

    # Pooled exponent: ratio of summed shifts, which weights edges by precision far
    # better than averaging 20 noisy per-edge ratios.
    tot1 = np.array([[dF(1, t, s, sel[t]) for (t, s) in edges] for sel in draws]).sum(axis=1)
    tot3 = np.array([[dF(3, t, s, sel[t]) for (t, s) in edges] for sel in draws]).sum(axis=1)
    pr = tot3 / tot1
    pg = np.log(pr) / math.log(dose_ratio)
    p_ratio = sum(r["dF_pin3"] for r in rows) / sum(r["dF_pin1"] for r in rows)
    p_gamma = math.log(p_ratio) / math.log(dose_ratio)
    print(f"\nPOOLED over {len(edges)} edges")
    print(f"  response ratio  = {p_ratio:.3f}   95% CI [{np.percentile(pr,2.5):.3f}, "
          f"{np.percentile(pr,97.5):.3f}]     (dose ratio {dose_ratio:.3f})")
    print(f"  exponent gamma  = {p_gamma:.3f}   95% CI [{np.percentile(pg,2.5):.3f}, "
          f"{np.percentile(pg,97.5):.3f}]")
    print(f"    gamma = 1 -> linear through zero (Gaussian / elliptical)")
    print(f"    gamma > 1 -> soft threshold (sparse / heavy-tailed factors)")
    print(f"    gamma < 1 -> saturating")
    p_lin = float(2 * min((pg < 1).mean(), (pg > 1).mean()))
    print(f"  bootstrap two-sided p against gamma = 1: {p_lin:.3f}")

    # Estimator B: threshold intercept across edges.
    x = np.array([r["dF_pin1"] for r in rows])
    y = np.array([r["dF_pin3"] for r in rows])
    slope, icept = np.polyfit(x, y, 1)
    bs = []
    for sel in draws[:1000]:
        xb = np.array([dF(1, t, s, sel[t]) for (t, s) in edges])
        yb = np.array([dF(3, t, s, sel[t]) for (t, s) in edges])
        bs.append(np.polyfit(xb, yb, 1))
    bs = np.array(bs)
    xint = -icept / slope if slope != 0 else float("nan")
    xints = -bs[:, 1] / bs[:, 0]
    print(f"\nCROSS-EDGE FIT  dF3 = {slope:.3f} * dF1 + {icept:+.5f}")
    print(f"  intercept 95% CI [{np.percentile(bs[:,1],2.5):+.5f}, "
          f"{np.percentile(bs[:,1],97.5):+.5f}]  (zero = linear export)")
    print(f"  implied x-intercept (threshold) = {xint:+.5f}  95% CI "
          f"[{np.percentile(xints,2.5):+.5f}, {np.percentile(xints,97.5):+.5f}]")
    print(f"  edge dF at pin 1 spans [{x.min():.4f}, {x.max():.4f}] -- a threshold can "
          f"only be located inside that range")
    print("  CONFOUND: cross-edge spread varies K(A,B), not pin size. Corroborating only.")

    out = args.out or os.path.join(ROOT, "data", "analysis",
                                   f"cycle_dose_response_{C.key_of(args.theme)}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"theme": args.theme, "keys": keys, "dose_ratio": dose_ratio,
               "pins_on_axis": [3, 1], "pin2_off_axis": 2 in arms, "edges": rows,
               "pooled_ratio": p_ratio, "pooled_ratio_ci":
                   [float(np.percentile(pr, 2.5)), float(np.percentile(pr, 97.5))],
               "pooled_gamma": p_gamma, "pooled_gamma_ci":
                   [float(np.percentile(pg, 2.5)), float(np.percentile(pg, 97.5))],
               "p_vs_linear": p_lin,
               "cross_edge": {"slope": float(slope), "intercept": float(icept),
                              "intercept_ci": [float(np.percentile(bs[:, 1], 2.5)),
                                               float(np.percentile(bs[:, 1], 97.5))],
                              "x_intercept": float(xint),
                              "x_intercept_ci": [float(np.percentile(xints, 2.5)),
                                                 float(np.percentile(xints, 97.5))]}},
              open(out, "w"), indent=1)
    print("\nwrote", out)

    fig_path = args.fig or os.path.join(ROOT, "data", "figures",
                                        f"cycle_dose_response_{C.key_of(args.theme)}.png")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # Left: the dose-response itself, two doses per edge plus the forced origin.
    for r in rows:
        a1.plot([dose_ratio, 1.0], [r["dF_pin3"], r["dF_pin1"]], "-", color="0.75", lw=0.8)
    a1.plot([dose_ratio] * len(rows), [r["dF_pin3"] for r in rows], "o", ms=4,
            color="tab:blue", label=f"pin 3 (lr {C.PIN_LR[3]:.1e})")
    a1.plot([1.0] * len(rows), [r["dF_pin1"] for r in rows], "o", ms=4,
            color="tab:red", label=f"pin 1 (lr {C.PIN_LR[1]:.1e})")
    md1 = float(np.median([r["dF_pin1"] for r in rows]))
    xs = np.linspace(0, 1.15, 100)
    a1.plot(xs, md1 * xs, "-", color="black", lw=1.4, label="linear through zero ($\\gamma$=1)")
    a1.plot(xs, md1 * xs ** 2, "--", color="tab:green", lw=1.4, label="threshold ($\\gamma$=2)")
    a1.plot(xs, md1 * xs ** 0.5, ":", color="tab:orange", lw=1.4, label="saturating ($\\gamma$=0.5)")
    a1.set_xlabel("pin dose (learning rate, relative to pin 1)")
    a1.set_ylabel("exported shift  $\\Delta F(A\\rightarrow B)$")
    a1.set_title(f"{args.theme}: export vs pin dose\ntwo doses on one axis -- a local slope, "
                 f"not a curvature", fontsize=10)
    a1.set_xlim(0, 1.15)
    a1.set_ylim(bottom=0)
    a1.legend(fontsize=8)
    a1.grid(color="0.93", lw=0.6)
    a1.set_axisbelow(True)

    # Right: the cross-edge fit and where a threshold would have to sit.
    a2.errorbar(x, y, fmt="o", ms=5, color="tab:purple")
    xr = np.linspace(0, x.max() * 1.05, 50)
    a2.plot(xr, slope * xr + icept, "-", color="black", lw=1.4,
            label=f"fit: slope {slope:.2f}, intercept {icept:+.4f}")
    a2.plot(xr, p_ratio * xr, "--", color="0.55", lw=1.2, label="through origin")
    a2.axhline(0, color="0.7", lw=0.8)
    a2.axvline(0, color="0.7", lw=0.8)
    a2.set_xlabel("$\\Delta F$ at pin 1")
    a2.set_ylabel("$\\Delta F$ at pin 3")
    a2.set_title("cross-edge: does the weak end fall off?\n(varies K, not pin -- corroborating "
                 "only)", fontsize=10)
    a2.legend(fontsize=8)
    a2.grid(color="0.93", lw=0.6)
    a2.set_axisbelow(True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    print("wrote", fig_path)


if __name__ == "__main__":
    main()
