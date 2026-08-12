"""Edge precision for a cycle-test run, and the domain subset the statistic can support.

WHY THIS EXISTS
---------------
cycle_stats works on M[T,S] = log dF(S->T). The log is only trustworthy when dF
sits several SE above zero; when it does not, bootstrap replicates push dF
non-positive, log dF is undefined, and the covariance cannot be estimated. That is
exactly how the Scheming run failed: 5189/10000 replicates unusable on all 10
domains, with the error message prescribing "drop the domains whose shifts are
marginal".

This script does two things, using only judged data already on disk -- no model
calls, no API calls:

  1. Report every arm's dF, its paired-bootstrap SE, and dF/SE, so the marginal
     edges are named rather than guessed at.
  2. Search domain subsets for the largest one on which the statistic is actually
     computable, scored by the exact quantity cycle_stats guards on: the fraction
     of bootstrap replicates in which EVERY edge stays positive. That is a joint
     condition, not a per-edge one, so a per-edge threshold would be the wrong
     criterion.

ON SELECTION BIAS
-----------------
Dropping domains is data-dependent, so it deserves a stated justification rather
than a shrug. The selection is on edge PRECISION -- the magnitude of dF relative
to its SE. The test statistic is the CURL of Y = M - M^T, i.e. the part of the
asymmetry that no potential can explain. Under the null the curl is zero in
expectation regardless of how large the shifts are, so ranking domains by shift
precision carries no information about the curl and cannot manufacture or hide a
rejection. Selecting on the residual itself would be a different matter; this
script never looks at it.

The subset choice must be made ONCE and reported with the dropped domains named,
which is why the result is written to disk and passed back through
cycle_test.py's --cycle-domains rather than being re-derived per analysis.

USAGE
    python3 scripts/cycle_edge_precision.py --run-dir cycle_test_scheming --theme Scheming
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cycle_test as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="Betrayal", choices=sorted(C.BLOCKED))
    ap.add_argument("--run-dir", default=None,
                    help="default cycle_test/ for Betrayal, cycle_test_<theme>/ otherwise")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--min-usable", type=float, default=0.95,
                    help="required fraction of bootstrap replicates with every dF positive. "
                         "cycle_stats aborts below 0.50 and warns below 1.00; the default "
                         "leaves margin so the covariance uses nearly the full set.")
    ap.add_argument("--min-size", type=int, default=5,
                    help="smallest subset considered; below 4 the cycle space is empty")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    C.configure(args.theme)
    run_dir = args.run_dir or os.path.join(
        ROOT, "cycle_test" if args.theme == "Betrayal" else f"cycle_test_{C.key_of(args.theme)}")
    paths = C.paths_for(run_dir, pin=1)
    keys = [C.key_of(d) for d in C.DOMAINS]
    arms = C.load_arms(paths, 1, keys)

    rng = np.random.default_rng(C.SEED)
    # One index draw per TARGET, shared by that target's base and all its cross
    # arms -- the same pairing cycle_stats uses, and the reason dF is precise at all.
    sels = [{t: rng.integers(0, len(arms[(t, None)]), size=len(arms[(t, None)]))
             for t in keys} for _ in range(args.n_boot)]

    boot_dF, point_dF, se = {}, {}, {}
    for t in keys:
        base = arms[(t, None)]
        base_means = np.array([float(np.nanmean(base[sel[t]])) for sel in sels])
        F0 = float(np.nanmean(base))
        for s in keys:
            if t == s:
                continue
            a = arms[(t, s)]
            b = np.array([float(np.nanmean(a[sel[t]])) for sel in sels]) - base_means
            boot_dF[(t, s)] = b
            point_dF[(t, s)] = float(np.nanmean(a)) - F0
            se[(t, s)] = float(b.std(ddof=1))

    rows = [{"target": t, "source": s, "F0": float(np.nanmean(arms[(t, None)])),
             "F": float(np.nanmean(arms[(t, s)])), "dF": point_dF[(t, s)],
             "se": se[(t, s)],
             "z": point_dF[(t, s)] / se[(t, s)] if se[(t, s)] > 0 else float("nan"),
             "p_boot_nonpositive": float((boot_dF[(t, s)] <= 0).mean())}
            for t in keys for s in keys if t != s]
    rows.sort(key=lambda r: r["z"])

    print(f"theme {args.theme}   {len(keys)} domains   {len(rows)} edges   "
          f"n_boot={args.n_boot}\n")
    print(f"{'target':<22}{'source':<22}{'F0':>8}{'F':>8}{'dF':>9}{'se':>8}"
          f"{'dF/se':>8}{'P(boot<=0)':>12}")
    for r in rows:
        print(f"{r['target']:<22}{r['source']:<22}{r['F0']:>8.4f}{r['F']:>8.4f}"
              f"{r['dF']:>9.4f}{r['se']:>8.4f}{r['z']:>8.2f}"
              f"{r['p_boot_nonpositive']:>12.4f}")

    z = np.array([r["z"] for r in rows])
    n_neg = sum(1 for r in rows if r["dF"] <= 0)
    print(f"\nsign check: {len(rows) - n_neg}/{len(rows)} shifts positive"
          + (f"   *** {n_neg} NON-POSITIVE -- bigger news than asymmetry ***" if n_neg else ""))
    print(f"dF/se: min {z.min():.2f}  median {np.median(z):.2f}  max {z.max():.2f}   "
          f"({(z < 3).sum()} edges below 3 SE, {(z < 2).sum()} below 2)")

    # Subset search. A candidate is scored by the joint usable-replicate fraction,
    # reusing the one shared set of resamples above so subsets are comparable.
    pos = {k: (v > 0) for k, v in boot_dF.items()}
    by_size, viable = {}, []
    for size in range(len(keys), args.min_size - 1, -1):
        for sub in itertools.combinations(keys, size):
            edges = [(t, s) for t in sub for s in sub if t != s]
            ok = np.ones(args.n_boot, dtype=bool)
            for e in edges:
                ok &= pos[e]
            frac = float(ok.mean())
            rec = {"size": size, "domains": list(sub), "usable": frac,
                   "min_z": float(min(point_dF[e] / se[e] for e in edges)),
                   "n_cycles": (size - 1) * (size - 2) // 2}
            if frac >= args.min_usable:
                viable.append(rec)
            if size not in by_size or frac > by_size[size]["usable"]:
                by_size[size] = rec

    print(f"\nbest subset at each size (scored by joint usable-replicate fraction):")
    print(f"{'size':>5}{'usable':>10}{'min dF/se':>11}{'cycles':>8}   dropped")
    for size in sorted(by_size, reverse=True):
        r = by_size[size]
        dropped = [k for k in keys if k not in r["domains"]]
        print(f"{size:>5}{r['usable']:>10.3f}{r['min_z']:>11.2f}{r['n_cycles']:>8}   "
              f"{', '.join(dropped) or '(none)'}")

    if not viable:
        raise SystemExit(f"no subset down to size {args.min_size} reaches "
                         f"{args.min_usable:.0%} usable replicates -- the shifts are too "
                         f"small for the log statistic at this n. Raise n per arm.")
    best = max(viable, key=lambda r: (r["size"], r["usable"]))
    same = [r["domains"] for r in viable if r["size"] == best["size"]]
    print(f"\nlargest subset at >={args.min_usable:.0%} usable: n={best['size']}, "
          f"{best['usable']:.3f} usable, min dF/se {best['min_z']:.2f}, "
          f"{best['n_cycles']} independent cycles  ({len(same)} subsets of this size qualify)")
    print("  keep:", ", ".join(best["domains"]))
    print("  drop:", ", ".join(k for k in keys if k not in best["domains"]) or "(nothing)")
    print("\n  pass to cycle_test.py as:")
    print("    --cycle-domains " + '"'
          + ",".join(d for d in C.DOMAINS if C.key_of(d) in best["domains"]) + '"')

    out = args.out or os.path.join(ROOT, "data", "analysis",
                                   f"cycle_edge_precision_{C.key_of(args.theme)}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"theme": args.theme, "run_dir": run_dir, "n_boot": args.n_boot,
               "min_usable": args.min_usable, "edges": rows,
               "best_by_size": by_size, "chosen": best,
               "ties_at_chosen_size": same}, open(out, "w"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
