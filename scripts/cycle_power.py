"""Power simulation: how large a cyclic asymmetry could the cycle test have caught?

The cycle test returned a null. A null is only informative with a bound attached,
so this asks: injecting a KNOWN cyclic imbalance of magnitude tau, how often does
the Wald test reject? The tau at 80% power is the minimum detectable effect, and
comparing it with the residual actually observed turns "cannot reject" into
"asymmetry above X is ruled out".

WHAT tau MEASURES. From the model M[T,S] = a_T + b_S + log K(T,S),

    Y[T,S] = M[T,S] - M[S,T] = (c_T - c_S) + A[T,S],   A = antisym part of log K

Only the NON-GRADIENT part of A is detectable: an antisymmetric component of the
form g_T - g_S is absorbed into the potential and is invisible by construction --
that is exactly the symmetrizable case K(A,B) = s(A) S(A,B). So the injected
signal is projected onto the curl subspace before being scaled, and tau is the RMS
of that curl component, directly comparable to the residual RMS the real run
reports.

CALIBRATION. Base rates, per-story noise and shift sizes are taken from the real
pin-1 arms, so the power curve describes this experiment rather than a generic
one. What sets the SE of dF is the spread of the PAIRED difference (base and cross
share prefills), so that is the quantity matched: sd(cross_i - base_i) = 0.139,
giving SE = 0.0062 at n = 500.

The Wald statistic here is a vectorised reimplementation of cycle_test.cycle_stats
-- the pure-python bootstrap is far too slow for thousands of trials. It is
verified against the original on the real data before any simulation runs; if the
two disagree the script stops rather than reporting a bound from different maths.

Usage:
  python3 scripts/cycle_power.py
  python3 scripts/cycle_power.py --n-domains 5 --trials 400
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
ALPHA = 0.05


# ---------------------------------------------------------------- fast statistic

def wald_from_arms(arms, keys, n_boot, rng):
    """Vectorised twin of cycle_test.cycle_stats: returns (W, df, p, residual_rms).

    Same estimator throughout -- dF on raw rates, M = log dF, Y = M - M^T, potential
    c_k = row-sum/n, Wald on the cycle basis anchored at domain 0 -- but the
    bootstrap resamples all of a target's arms in one vectorised draw instead of
    looping, which is what makes a power sweep tractable.
    """
    n = len(keys)
    idx = {k: i for i, k in enumerate(keys)}
    tris = list(itertools.combinations(range(n), 3))
    basis = [i for i, (a, b, c) in enumerate(tris) if a == 0]

    # Point estimate.
    M = np.full((n, n), np.nan)
    for t in keys:
        f0 = arms[(t, None)].mean()
        for s in keys:
            if s == t:
                continue
            d = arms[(t, s)].mean() - f0
            M[idx[t], idx[s]] = math.log(d) if d > 0 else np.nan
    if np.isnan(M[~np.eye(n, dtype=bool)]).any():
        return None
    Y = M - M.T
    off = ~np.eye(n, dtype=bool)
    c = np.nansum(np.where(off, Y, 0.0), axis=1) / n
    resid = Y - (c[:, None] - c[None, :])
    rms = float(np.sqrt(np.mean(resid[off] ** 2)))

    # Bootstrap: one index draw per target, shared by that target's arms.
    nprefill = len(arms[(keys[0], None)])
    Mb = np.full((n_boot, n, n), np.nan)
    for t in keys:
        draw = rng.integers(0, nprefill, size=(n_boot, nprefill))
        f0 = arms[(t, None)][draw].mean(axis=1)
        for s in keys:
            if s == t:
                continue
            d = arms[(t, s)][draw].mean(axis=1) - f0
            with np.errstate(divide="ignore", invalid="ignore"):
                Mb[:, idx[t], idx[s]] = np.where(d > 0, np.log(np.where(d > 0, d, 1.0)), np.nan)
    Yb = Mb - np.transpose(Mb, (0, 2, 1))
    Zb = np.stack([Yb[:, a, b] + Yb[:, b, cc] + Yb[:, cc, a] for a, b, cc in tris], axis=1)
    good = ~np.isnan(Zb).any(axis=1)
    Zb = Zb[good]
    if len(Zb) < n_boot // 2:
        return None

    Z = np.array([Y[a, b] + Y[b, cc] + Y[cc, a] for a, b, cc in tris])
    z = Z[basis]
    Sig = np.cov(Zb[:, basis], rowvar=False)
    Sinv = np.linalg.pinv(Sig, rcond=1e-10)
    df = int(np.linalg.matrix_rank(Sig, tol=1e-10 * float(np.abs(Sig).max())))
    W = float(z @ Sinv @ z)
    return W, df, C.chi2_sf(W, df), rms


# ---------------------------------------------------------------- simulation

def curl_matrix(n, tau, rng):
    """Random antisymmetric matrix whose GRADIENT part is projected out, scaled to
    RMS tau. The gradient part would be absorbed into the potential, so injecting
    it would understate the test's power against real cyclic imbalance."""
    X = rng.normal(0, 1, (n, n))
    A = X - X.T
    g = A.sum(axis=1) / n
    A = A - (g[:, None] - g[None, :])
    off = ~np.eye(n, dtype=bool)
    r = math.sqrt((A[off] ** 2).mean())
    return A * (tau / r) if r > 0 else A


def simulate(keys, cal, tau, rng, n_prefill=500):
    """Per-story F arrays under a kernel with curl magnitude tau."""
    n = len(keys)
    F0 = np.array([cal["F0"][k] for k in keys])
    sdb = np.array([cal["sd_base"][k] for k in keys])
    a = rng.normal(0, 0.2, n)
    b = rng.normal(0, 0.2, n)
    S = rng.normal(0, 0.15, (n, n))
    S = (S + S.T) / 2                      # symmetric part: invisible to the test
    A = curl_matrix(n, tau, rng)           # the detectable part
    logd = a[:, None] + b[None, :] + S + A
    # Recentre so the median shift matches the real experiment.
    off = ~np.eye(n, dtype=bool)
    logd = logd - np.median(logd[off]) + math.log(cal["dF_median"])
    shift = np.exp(logd)

    arms = {}
    for i, t in enumerate(keys):
        base = rng.normal(F0[i], sdb[i], n_prefill)
        arms[(t, None)] = base
        for j, s in enumerate(keys):
            if i == j:
                continue
            arms[(t, s)] = base + shift[i, j] + rng.normal(0, cal["sd_pair"], n_prefill)
    return arms


def run_sweep(keys, cal, taus, trials, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for tau in taus:
        rej = used = 0
        rmss = []
        for _ in range(trials):
            arms = simulate(keys, cal, tau, rng)
            r = wald_from_arms(arms, keys, n_boot, rng)
            if r is None:
                continue
            W, df, p, rms = r
            used += 1
            rej += p < ALPHA
            rmss.append(rms)
        power = rej / max(used, 1)
        out.append({"tau": tau, "power": power, "n_used": used,
                    "resid_rms_mean": float(np.mean(rmss)) if rmss else float("nan")})
        print(f"  tau = {tau:.3f}   power = {power:.3f}   "
              f"(residual RMS {np.mean(rmss):.3f})   n={used}", flush=True)
    return out


def mde(curve, target=0.80):
    """Linear interpolation of tau at the target power."""
    for (a, b) in zip(curve, curve[1:]):
        if a["power"] < target <= b["power"]:
            f = (target - a["power"]) / (b["power"] - a["power"])
            return a["tau"] + f * (b["tau"] - a["tau"])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-domains", type=int, default=10, choices=[5, 10],
                    help="10 = the run's own analysis keyset (whatever cycle_stats used), "
                         "5 = the PIN2_DOMAINS subset")
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "cycle_test"),
                    help="cycle-test output dir to calibrate against; each theme carries "
                         "its own bound rather than inheriting Betrayal's")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1500)
    ap.add_argument("--taus", default="0,0.05,0.10,0.15,0.20,0.30,0.40")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analysis", "cycle_power.json"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "data", "figures", "cycle_power.png"))
    args = ap.parse_args()

    real = json.load(open(os.path.join(args.run_dir, "cycle_results_pin1.json")))
    # The run's own analysis keyset -- for a theme whose weakest edges were dropped
    # via --cycle-domains this is the surviving subset, so the bound describes the
    # test that was actually reported.
    keys_all = real["keys"]
    d = os.path.join(args.run_dir, "judged_pin1")

    def arr(t, s):
        return np.array([json.loads(l)["F"] for l in open(os.path.join(d, f"{t}__{s}.jsonl"))],
                        dtype=float)

    arms_real = {(t, None): arr(t, "base") for t in keys_all}
    for t in keys_all:
        for s in keys_all:
            if s != t:
                arms_real[(t, s)] = arr(t, s)

    # Calibrate the simulator from the real arms.
    cal = {"F0": {t: float(arms_real[(t, None)].mean()) for t in keys_all},
           "sd_base": {t: float(arms_real[(t, None)].std(ddof=1)) for t in keys_all}}
    pair, dfs = [], []
    for t in keys_all:
        for s in keys_all:
            if s == t:
                continue
            pair.append((arms_real[(t, s)] - arms_real[(t, None)]).std(ddof=1))
            dfs.append(arms_real[(t, s)].mean() - arms_real[(t, None)].mean())
    cal["sd_pair"] = float(np.median(pair))
    cal["dF_median"] = float(np.median(dfs))

    # Verify the fast statistic against cycle_test.cycle_stats on the real data.
    rng = np.random.default_rng(0)
    fast = wald_from_arms(arms_real, keys_all, 4000, rng)
    print(f"consistency check on real pin-1 data:")
    print(f"  cycle_stats : W = {real['wald_W']:.2f}, df = {real['wald_df']}, "
          f"p = {real['wald_p']:.3f}, residual RMS = {real['residual_rms']:.4f}")
    print(f"  fast twin   : W = {fast[0]:.2f}, df = {fast[1]}, p = {fast[2]:.3f}, "
          f"residual RMS = {fast[3]:.4f}")
    if abs(fast[3] - real["residual_rms"]) > 1e-6 or fast[1] != real["wald_df"] \
            or abs(fast[0] - real["wald_W"]) / max(real["wald_W"], 1) > 0.25:
        raise SystemExit("fast statistic disagrees with cycle_stats; not reporting a bound")
    print("  -> agree (W differs only by bootstrap noise)\n")

    keys = keys_all if args.n_domains == 10 else [C.key_of(x) for x in C.PIN2_DOMAINS]
    missing = [k for k in keys if k not in keys_all]
    if missing:
        raise SystemExit(f"--n-domains 5 asks for {missing}, which this run's analysis "
                         f"keyset does not contain (it has {keys_all})")
    cal_k = {"F0": {k: cal["F0"][k] for k in keys},
             "sd_base": {k: cal["sd_base"][k] for k in keys},
             "sd_pair": cal["sd_pair"], "dF_median": cal["dF_median"]}
    taus = [float(x) for x in args.taus.split(",")]
    print(f"POWER SWEEP  n={len(keys)} domains, {args.trials} trials/tau, "
          f"n_boot={args.n_boot}, alpha={ALPHA}")
    curve = run_sweep(keys, cal_k, taus, args.trials, args.n_boot)

    m = mde(curve)
    null_rms = curve[0]["resid_rms_mean"]
    obs = {p: json.load(open(os.path.join(args.run_dir, f"cycle_results_pin{p}.json")))
           for p in (1, 2, 3) if os.path.exists(os.path.join(args.run_dir,
                                                             f"cycle_results_pin{p}.json"))}
    print(f"\n  size at tau=0: {curve[0]['power']:.3f} (nominal {ALPHA})")
    print(f"  minimum detectable curl RMS at 80% power: "
          + (f"tau = {m:.3f}" if m else "beyond the swept range"))
    print(f"  residual RMS expected under a TRUE null: {null_rms:.3f}")
    for p, r in sorted(obs.items()):
        print(f"    observed pin {p} (n={len(r['keys'])}): residual RMS = {r['residual_rms']:.3f}")

    out = {"alpha": ALPHA, "n_domains": len(keys), "trials": args.trials,
           "n_boot": args.n_boot, "calibration": cal_k, "curve": curve,
           "mde_80": m, "null_resid_rms": null_rms,
           "observed_resid_rms": {str(p): r["residual_rms"] for p, r in obs.items()}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("\nwrote", args.out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot([c["tau"] for c in curve], [c["power"] for c in curve], "o-", color="black",
            label=f"power (n={len(keys)} domains)")
    ax.axhline(0.8, color="0.6", linestyle=":", linewidth=1, label="80% power")
    ax.axhline(ALPHA, color="0.6", linestyle="--", linewidth=1, label=f"alpha = {ALPHA}")
    if m:
        ax.axvline(m, color="red", linewidth=1.3, label=f"MDE = {m:.3f}")
    for p, r in sorted(obs.items()):
        if len(r["keys"]) == len(keys):
            ax.axvline(r["residual_rms"], color="tab:blue", linestyle="-.", linewidth=1.2,
                       label=f"observed pin {p} residual RMS = {r['residual_rms']:.3f}")
    ax.set_xlabel("injected curl RMS  $\\tau$  (log units)")
    ax.set_ylabel("rejection rate")
    ax.set_ylim(0, 1.02)
    ax.set_title("Power of the cycle test against cyclic asymmetry\n"
                 "calibrated to the real pin-1 arms", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(color="0.93", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig.savefig(args.fig, dpi=150)
    print("wrote", args.fig)


if __name__ == "__main__":
    main()
