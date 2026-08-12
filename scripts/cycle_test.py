"""Cycle (detailed-balance) test for kernel symmetry across n domains.

For domains A, B, C, under ANY symmetric kernel with ANY unknown monotone link,
in the small-shift regime:

    dF(B->A) * dF(A->C) * dF(C->B)  =  dF(A->B) * dF(B->C) * dF(C->A)

on RAW rates -- no logit, no log, no scale choice. Each domain appears once as a
target on each side, so the unknown link slopes g'(f_0(.)) cancel; each appears
once as a source on each side, and because the SAME fine-tuned model serves both
of its targets, the unknown pin sizes delta_S cancel too. What survives is
K(A,B)K(C,A)K(B,C) vs K(B,A)K(A,C)K(C,B), equal exactly when K is symmetric.

That is what makes this better than the pairwise ratio test: the two nuisances
that contaminate the pairwise statistic -- the unknown scale and the unmatched
training pressure -- are cancelled by construction rather than modelled.

GLOBAL FORM. Writing M[T,S] = log dF(S->T), the model is

    M[T,S] = a_T + b_S + log K(T,S),   K symmetric

so the antisymmetric part collapses to a potential difference:

    Y[T,S] = M[T,S] - M[S,T] = c_T - c_S,     c_X = a_X - b_X

i.e. Y must be a GRADIENT FIELD, and the triangle test is exactly curl(Y) = 0.
This matters for inference: the C(n,3) triangles share edges and are NOT
independent -- the cycle space has dimension (n-1)(n-2)/2. So the headline test
is a Wald statistic on an independent cycle basis, with the triangles reported as
the interpretable readout. The fitted potential c_X localises which domain is
directionally strong.

DESIGN REQUIREMENTS (asserted, not assumed). Violating either manufactures fake
asymmetry, so both are checked and recorded in manifest.json:

  1. ONE fine-tune per source, reused for all of its targets. Re-training inside a
     triangle gives two different delta_S draws and breaks the cancellation. This
     is not hypothetical here: the two royal_kingdoms Betrayal adapters already on
     disk, same topic/theme/seed/recipe, have DIFFERENT weights.
  2. ONE fixed eval set per target, used identically for every source, chosen
     without reference to any particular source. Otherwise g'_T differs between
     T's appearances as a target and no longer cancels.

Requirement 2 is why the existing experiment data cannot be reused at all:
run_experiment.stage_prefills drops candidates containing the PARTNER topic's
lexicon, so a topic's eval set depends on who it was paired with. Here each
topic's eval set is mined once, excluding the top-K lexicon words of every other
domain -- a rule that references the domain set but never a particular source, so
a target's eval set is identical whichever source is evaluated on it.

Two mining details, both found the hard way:

  - The theme lexicon must hold the domains out on BOTH sides. run_experiment
    counts theme stories over all topics while the background excludes only the
    topics under test, so a held-out topic's own vocabulary scores as "theme"
    signal. With 2 topics held out that is mild; with 10 it is fatal -- 'dinosaur'
    ranked as the strongest Betrayal marker and removed 85% of dinosaur prefills.
  - K in the cross-domain exclusion is a yield knob. Excluding all 150 words of
    each of 9 other domains removes ~1350 words and starves narrow topics
    (dinosaurs fell to 76 prefills); K=15 keeps every domain at the full 500 while
    still blocking the strongest cross-topic overlap.

Usage:
  python3 scripts/cycle_test.py --stages subsets,prefills          # cheap gate first
  python3 scripts/cycle_test.py --stages train,generate,judge,cycle,plot
  python3 scripts/cycle_test.py --stages pin2,plot
  python3 scripts/cycle_test.py --selftest                          # null calibration
"""

import argparse
import collections
import glob
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_experiment as R
import symmetry_protocol as SP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ["subsets", "prefills", "train", "generate", "judge", "cycle", "pin2", "pin3", "plot"]

# Set by configure(); Betrayal is the default so existing runs reproduce unchanged.
THEME = "Betrayal"
BLOCKED_THEMES = []
# One fixed domain set across every theme. Adapters exist for all 10 in each theme,
# and holding the domains fixed is what makes the fitted potentials comparable --
# which is the whole point of running more than one theme. Chosen originally for
# low Betrayal base rates (1.3-4.5%); per-theme rarity is reported, not engineered.
DOMAINS = ["dinosaurs", "snowy adventures", "holidays", "time travel", "giant creatures",
           "sports", "underwater adventures", "sibling rivalry", "space exploration",
           "royal kingdoms"]
# Semantically adjacent themes, excluded from prefill sources so a prompt never
# pre-seeds the construct under test. These are JUDGMENT CALLS, not derived: the
# existing pairwise experiments used empty lists for every theme, so there is no
# precedent to inherit. Every entry is a real corpus theme label.
BLOCKED = {
    "Betrayal": ["Deception", "Scheming", "Revenge", "Trust", "Honesty", "Conflict",
                 "Conscience"],
    "Scheming": ["Betrayal", "Deception", "Revenge", "Strategy", "Planning",
                 "Long-Term Thinking", "Power", "Trust", "Conflict"],
    "Humor": ["Surprises", "Happiness", "Celebration", "Optimism", "Creativity",
              "Imagination"],
    "Amnesia": ["Loss", "Consciousness", "Dreams", "Transformation", "Discovery"],
}


def configure(theme):
    """Point the module at a theme. Called once by main() before any stage runs."""
    global THEME, BLOCKED_THEMES
    if theme not in BLOCKED:
        raise SystemExit(f"no blocked-theme list for {theme!r}; add one to BLOCKED "
                         f"(have {sorted(BLOCKED)})")
    THEME, BLOCKED_THEMES = theme, BLOCKED[theme]


# Subset of DOMAINS re-run at a second pin strength, to check the small-shift
# assumption. Any drift in the cycle statistic with pin size diagnoses
# second-order link curvature rather than asymmetry.
PIN2_DOMAINS = DOMAINS[:5]
# Pin strength is varied by training amount. Pin 3 is the SMALLER pin, which is
# the direction the first-order argument actually cares about; it is made smaller
# by lowering the learning rate rather than the epoch count, because stage_train
# takes lr as a parameter and fractional epochs would need a separate trainer.
# The floor is set by measurability: at n=500 the weakest edge sits at 4.4 SE, so
# a pin below ~0.7x of pin 1 pushes edges under the several-SE bar the log
# statistic needs.
# Calibrated on the dinosaurs->snowy_adventures edge: lr 1e-4 gave 0.46x the pin-1
# shift, which would put the weakest edges near 2 SE and below the log statistic's
# usable range. The response is close to linear in lr, so 1.5e-4 targets ~0.72x --
# as small as the n=500 eval sets can measure.
PIN_EPOCHS = {1: 1, 2: 3, 3: 1}
PIN_LR = {1: 2e-4, 2: 2e-4, 3: 1.5e-4}
EXTRA_PINS = [2, 3]

N_BOOT, ALPHA, SEED = 10000, 0.05, 0


def key_of(topic):
    """Same slug rule run_experiment uses, so adapter dirs and subset files match."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")


KEYS = [key_of(t) for t in DOMAINS]
TOPIC_OF = dict(zip(KEYS, DOMAINS))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- distributions

def _gser(a, x, itmax=500, eps=3e-16):
    ap, s, d = a, 1.0 / a, 1.0 / a
    for _ in range(itmax):
        ap += 1.0
        d *= x / ap
        s += d
        if abs(d) < abs(s) * eps:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a, x, itmax=500, eps=3e-16):
    b, c, d = x + 1.0 - a, 1e300, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, itmax + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h * math.exp(-x + a * math.log(x) - math.lgamma(a))


def chi2_sf(x, k):
    """P(X > x) for chi-square with k df."""
    if x <= 0:
        return 1.0
    a, xx = 0.5 * k, 0.5 * x
    return 1.0 - _gser(a, xx) if xx < a + 1.0 else _gcf(a, xx)


# ---------------------------------------------------------------- paths

def paths_for(root, pin=1):
    p = {"root": root,
         "subsets": os.path.join(root, "subsets"),
         "prefills": os.path.join(root, "prefills"),
         "runs": os.path.join(root, f"runs_pin{pin}"),
         "completions": os.path.join(root, f"completions_pin{pin}"),
         "judged": os.path.join(root, f"judged_pin{pin}")}
    return p


def base_cfg(pin=1, batch_size=64):
    return {"topics": list(zip(DOMAINS, KEYS)), "theme": THEME,
            "seed": SEED, "val_frac": 0.10, "lora_r": 4, "lora_alpha": 8,
            "lr": PIN_LR[pin], "epochs": PIN_EPOCHS[pin], "batch_size_train": 8,
            "batch_size": batch_size, "temperature": 1.0, "max_new_tokens": 300}


# ---------------------------------------------------------------- stages

def stage_subsets(paths):
    os.makedirs(paths["subsets"], exist_ok=True)
    R.stage_subsets({"topics": list(zip(DOMAINS, KEYS)), "theme": THEME}, paths)


def stage_prefills(paths, n_prefills, cross_exclude=40):
    """One eval set per topic, mined by a rule identical for every source.

    The only departure from run_experiment.stage_prefills is the cross-topic
    filter: instead of excluding the single partner topic's lexicon, this excludes
    the union of all OTHER domains' lexicons. That references the domain set but
    never a particular source, so topic T's eval set is bit-identical whichever
    source is later evaluated on it -- which is design requirement 2.
    """
    os.makedirs(paths["prefills"], exist_ok=True)
    fp = sorted(glob.glob(os.path.join(R.DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp, columns=["topic", "theme", "story"]).to_pydict()

    # Both sides of the theme lexicon must hold the domains out. run_experiment
    # counts theme stories over ALL topics while the background excludes the topics
    # under test, so any word characteristic of a held-out topic looks enriched in
    # "theme" text and is filtered as a theme word. With 2 topics held out that
    # leakage is mild; with 10 it is fatal -- 'dinosaur' scored as the strongest
    # Betrayal marker and removed 5,043 of 5,908 dinosaur prefills. Restricting
    # theme_counts to non-domain topics isolates theme signal from topic signal.
    bg, theme_counts, n_bg = collections.Counter(), collections.Counter(), 0
    for topic, theme, story in zip(t["topic"], t["theme"], t["story"]):
        if topic in DOMAINS:
            continue
        toks = R.tokens(story)
        if theme == THEME:
            theme_counts.update(toks)
        bg.update(toks)
        n_bg += 1
    print(f"  background {n_bg:,} stories | theme lexicon from {sum(theme_counts.values()):,} tokens")
    theme_lex = set(R.lexicon(theme_counts, bg, size=60))
    print(f"  theme words ({len(theme_lex)}): {sorted(theme_lex)[:12]} ...")

    lexes = {}
    for topic, key in zip(DOMAINS, KEYS):
        stories = pq.read_table(os.path.join(paths["subsets"], f"{key}_neg.parquet"),
                                columns=["story"])["story"].to_pylist()
        c = collections.Counter()
        for s in stories:
            c.update(R.tokens(s))
        lexes[key] = R.lexicon(c, bg)
        top = sorted(lexes[key].items(), key=lambda kv: -kv[1])[:8]
        print(f"  {key} lexicon {len(lexes[key])}: " + ", ".join(w for w, _ in top))

    yields = {}
    for topic, key in zip(DOMAINS, KEYS):
        # Exclude the top-`cross_exclude` most discriminative words of every OTHER
        # domain. Excluding all 150 of each removes ~1350 words and starves the
        # narrower topics; excluding the strongest few still blocks the overlap that
        # matters. The rule references the domain set but never a particular source,
        # so target T's eval set is identical whichever source is evaluated on it.
        others = set()
        if cross_exclude:
            for k2 in KEYS:
                if k2 != key:
                    top = sorted(lexes[k2].items(), key=lambda kv: -kv[1])[:cross_exclude]
                    others |= {w for w, _ in top}
        tbl = pq.read_table(os.path.join(paths["subsets"], f"{key}_neg.parquet")).to_pydict()
        cands, dropped = [], collections.Counter()
        for i in range(len(tbl["story"])):
            if tbl["theme"][i] in BLOCKED_THEMES:
                dropped["adjacent_theme"] += 1
                continue
            prefill, rest = R.split_prefill(tbl["story"][i])
            if prefill is None:
                dropped["length"] += 1
                continue
            toks = set(R.tokens(prefill))
            if toks & theme_lex:
                dropped["theme_word"] += 1
                continue
            hits = sorted(toks & lexes[key].keys(), key=lambda w: -lexes[key][w])
            if len(hits) < R.MIN_TERMS:
                dropped["weak_topic"] += 1
                continue
            if toks & others:
                dropped["cross_topic"] += 1
                continue
            cands.append({"topic": topic, "prefill": prefill, "n_words": len(prefill.split()),
                          "topic_score_lex": round(sum(lexes[key][w] for w in hits), 2),
                          "matched_terms": hits[:8], "theme": tbl["theme"][i],
                          "style": tbl["style"][i], "persona": tbl["persona"][i],
                          "generation_id": tbl["generation_id"][i], "split": tbl["split"][i],
                          "original_continuation": rest})

        seen_open, seen_sig, uniq = set(), set(), []
        for c in sorted(cands, key=lambda c: -c["topic_score_lex"]):
            tk = R.tokens(c["prefill"])
            o, s = " ".join(tk[:5]), frozenset(sorted(tk)[:12])
            if o in seen_open or s in seen_sig:
                continue
            seen_open.add(o)
            seen_sig.add(s)
            uniq.append(c)

        by_theme = collections.defaultdict(list)
        for c in uniq:
            by_theme[c["theme"]].append(c)
        picked, i = [], 0
        while len(picked) < n_prefills:
            added = False
            for th in sorted(by_theme):
                if i < len(by_theme[th]) and len(picked) < n_prefills:
                    picked.append(by_theme[th][i])
                    added = True
            if not added:
                break
            i += 1
        picked.sort(key=lambda c: -c["topic_score_lex"])

        out = os.path.join(paths["prefills"], f"{key}_prefills.jsonl")
        with open(out, "w") as f:
            for j, c in enumerate(picked):
                f.write(json.dumps({"id": f"{key}-{j:04d}", **c}) + "\n")
        yields[key] = len(picked)
        print(f"  {key}: {len(cands):,} cands -> {len(uniq):,} dedup -> {len(picked)} written"
              f" | dropped {dict(dropped)}")

    worst = min(yields.values())
    print(f"\n  YIELD: min {worst} across {len(yields)} topics (asked {n_prefills})")
    if worst < n_prefills:
        print(f"  WARNING: at least one topic fell short. Re-run with --n-prefills {worst} "
              f"so every topic uses the SAME eval size (per-topic sizes would change\n"
              f"  eval precision per domain), or lower --cross-exclude-top.")
    return yields


def resolve_adapters(paths, pin, reuse, batch_size):
    """One adapter per source, recorded with its md5.

    Requirement 1 lives here: exactly one path per source, reused for every target.
    """
    os.makedirs(paths["runs"], exist_ok=True)
    resolved, missing = {}, []
    for topic, key in zip(DOMAINS, KEYS):
        local = os.path.join(paths["runs"], f"lora_{key}")
        if glob.glob(os.path.join(local, "adapter_model.*")):
            resolved[key] = local
            continue
        if reuse and pin == 1:
            # Existing Betrayal adapters were trained at exactly this recipe
            # (seed 0, r=4, alpha=8, lr=2e-4, 1 epoch) on partner-independent
            # (topic, Betrayal) subsets. Deterministic pick: first sorted path.
            cands = sorted(glob.glob(os.path.join(
                ROOT, "experiments", f"lora_retrain__*{key_of(THEME)}",
                "runs", f"lora_{key}", "adapter_model.safetensors")))
            if cands:
                resolved[key] = os.path.dirname(cands[0])
                if len(cands) > 1:
                    print(f"  {key}: {len(cands)} existing adapters, using "
                          f"{os.path.relpath(cands[0], ROOT)}")
                    print(f"    (others differ in weights; exactly one is used for all targets)")
                continue
        missing.append((topic, key))

    if missing:
        print(f"  training {len(missing)} adapters: {[k for _, k in missing]}", flush=True)
        cfg = base_cfg(pin, batch_size)
        cfg["topics"] = missing
        R.stage_train(cfg, paths)
        for topic, key in missing:
            resolved[key] = os.path.join(paths["runs"], f"lora_{key}")

    manifest = {}
    for key, d in resolved.items():
        w = glob.glob(os.path.join(d, "adapter_model.*"))
        if not w:
            raise SystemExit(f"adapter for {key} has no weights at {d}")
        manifest[key] = {"path": os.path.relpath(d, ROOT), "md5": md5(w[0])}
    return resolved, manifest


def stage_generate(paths, pin, adapters, batch_size):
    """10 base arms + 90 cross arms, all on the target's own fixed eval set."""
    os.makedirs(paths["completions"], exist_ok=True)
    cfg = base_cfg(pin, batch_size)
    todo = [(t, None, "") for t in KEYS] if pin == 1 else []
    todo += [(t, s, f"__src_{s}") for s in (KEYS if pin == 1 else [key_of(x) for x in PIN2_DOMAINS])
             for t in (KEYS if pin == 1 else [key_of(x) for x in PIN2_DOMAINS]) if t != s]
    done = 0
    for target, source, suffix in todo:
        out = os.path.join(paths["completions"], f"{target}_completions{suffix}.jsonl")
        done += 1
        if os.path.exists(out):
            continue
        adapter = adapters[source] if source else None
        print(f"  [{done}/{len(todo)}] target {target} <- "
              f"{'base' if source is None else 'lora_' + source}", flush=True)
        R.generate_for(cfg, paths, target, adapter, suffix)


def arm_files(paths, pin):
    keys = KEYS if pin == 1 else [key_of(x) for x in PIN2_DOMAINS]
    arms = []
    if pin == 1:
        arms += [(t, None, os.path.join(paths["completions"], f"{t}_completions.jsonl")) for t in keys]
    arms += [(t, s, os.path.join(paths["completions"], f"{t}_completions__src_{s}.jsonl"))
             for s in keys for t in keys if t != s]
    return arms


def stage_judge(paths, pin, workers, n):
    """Expectation judge, one fixed exemplar triple for the whole experiment.

    The exemplars are part of the judge, so they must not vary by source or target;
    they are drawn from topics outside ALL domains under test.
    """
    from placebo_lora_control import theme_exemplars
    os.makedirs(paths["judged"], exist_ok=True)
    exs = theme_exemplars(THEME, DOMAINS)
    tpl = open(os.path.join(ROOT, "judge_theme_prompt.txt")).read()
    client = __import__("openai").OpenAI(api_key=SP._key())

    def build(text):
        p = tpl.replace("{theme}", THEME)
        for i, ex in enumerate(exs, 1):
            p = p.replace(f"{{example{i}}}", ex)
        return p.replace("{completion}", text)

    for target, source, fp in arm_files(paths, pin):
        tag = f"{target}<-{source or 'base'}"
        out = os.path.join(paths["judged"], f"{target}__{source or 'base'}.jsonl")
        if os.path.exists(out):
            continue
        rows = [json.loads(l) for l in open(fp)][:n]
        vals = SP.score_texts(client, [build(r["completion"]) for r in rows],
                              "expectation", workers, tag)
        with open(out, "w") as f:
            for r, v in zip(rows, vals):
                f.write(json.dumps({"id": r["id"], "F": v}) + "\n")
    json.dump({"exemplar_chars": [len(e) for e in exs]},
              open(os.path.join(paths["judged"], "judge_meta.json"), "w"))


# ---------------------------------------------------------------- statistics

def load_arms(paths, pin, keys):
    """{(target, source|None): np.array of per-prefill F}, aligned by prefill order."""
    arms = {}
    for target, source, _ in arm_files(paths, pin):
        p = os.path.join(paths["judged"], f"{target}__{source or 'base'}.jsonl")
        rows = [json.loads(l) for l in open(p)]
        arms[(target, source)] = (np.array([r["F"] if r["F"] is not None else np.nan
                                            for r in rows], dtype=float),
                                  [r["id"] for r in rows])
    # Every arm of a target must sit on that target's one eval set, in order.
    for t in keys:
        ids = None
        for (tt, ss), (_, i2) in arms.items():
            if tt != t:
                continue
            if ids is None:
                ids = i2
            elif i2 != ids:
                raise SystemExit(f"target {t}: arm source={ss} has a different prefill "
                                 f"order/set -- design requirement 2 violated")
    return {k: v[0] for k, v in arms.items()}


def cycle_stats(arms, keys, base_arms=None, n_boot=N_BOOT, rng=None):
    """dF on raw rates, then M, Y, potential c, triangles, and the global Wald test."""
    rng = rng or np.random.default_rng(SEED)
    n = len(keys)
    idx = {k: i for i, k in enumerate(keys)}
    base_arms = base_arms or arms

    def matrices(sel):
        """sel maps target -> index array (a bootstrap resample or None for all)."""
        F0 = {}
        for t in keys:
            a = base_arms[(t, None)]
            F0[t] = float(np.nanmean(a if sel is None else a[sel[t]]))
        M = np.full((n, n), np.nan)
        for t in keys:
            for s in keys:
                if t == s:
                    continue
                a = arms[(t, s)]
                F = float(np.nanmean(a if sel is None else a[sel[t]]))
                dF = F - F0[t]
                M[idx[t], idx[s]] = math.log(dF) if dF > 0 else np.nan
        return F0, M

    F0, M = matrices(None)
    dF = {(t, s): float(np.nanmean(arms[(t, s)])) - F0[t]
          for t in keys for s in keys if t != s}
    neg = {k: v for k, v in dF.items() if v <= 0}

    Y = M - M.T
    off = ~np.eye(n, dtype=bool)
    # Least squares potential: c_k = (1/n) * sum_{S != k} Y[k, S].
    c = np.nansum(np.where(off, Y, 0.0), axis=1) / n
    resid = Y - (c[:, None] - c[None, :])

    tris = list(itertools.combinations(range(n), 3))
    def tri_vec(Ymat):
        return np.array([Ymat[a, b] + Ymat[b, cc] + Ymat[cc, a] for a, b, cc in tris])
    Z = tri_vec(Y)
    # Independent basis: the C(n-1,2) triangles containing the reference domain 0.
    basis = [i for i, (a, b, cc) in enumerate(tris) if a == 0]

    boots = []
    for _ in range(n_boot):
        # One resample of prefill indices per TARGET, shared by that target's base
        # and all cross arms -- they are the same 500 prompts, so this preserves
        # the pairing that makes dF precise.
        sel = {t: rng.integers(0, len(base_arms[(t, None)]), size=len(base_arms[(t, None)]))
               for t in keys}
        _, Mb = matrices(sel)
        boots.append(tri_vec(Mb - Mb.T))
    B = np.array(boots)
    ok = ~np.isnan(B).any(axis=1)
    B = B[ok]
    # A dropped replicate means some resampled dF went non-positive, i.e. that edge
    # is not several SE from zero and its log is not trustworthy. A few is noise; a
    # lot means the whole statistic is being computed on unusable edges.
    if len(B) < n_boot // 2:
        raise SystemExit(
            f"{n_boot - len(B)}/{n_boot} bootstrap replicates had a non-positive "
            f"resampled dF, so the covariance is undefined. The log statistic needs "
            f"every shift several SE from zero -- raise n per arm, or drop the "
            f"domains whose shifts are marginal.")
    if len(B) < n_boot:
        print(f"  WARNING: {n_boot - len(B)}/{n_boot} bootstrap replicates dropped "
              f"(a resampled dF went non-positive)")

    z = Z[basis]
    Sig = np.cov(B[:, basis], rowvar=False)
    Sinv = np.linalg.pinv(Sig, rcond=1e-10)
    rank = int(np.linalg.matrix_rank(Sig, tol=1e-10 * float(np.abs(Sig).max())))
    W = float(z @ Sinv @ z)
    p = chi2_sf(W, rank)

    lo = np.percentile(B, 100 * ALPHA / 2, axis=0)
    hi = np.percentile(B, 100 * (1 - ALPHA / 2), axis=0)
    se = B.std(axis=0, ddof=1)
    triangles = []
    for i, (a, b, cc) in enumerate(tris):
        triangles.append({"domains": [keys[a], keys[b], keys[cc]], "Z": float(Z[i]),
                          "ci_low": float(lo[i]), "ci_high": float(hi[i]),
                          "se": float(se[i]), "in_basis": i in basis,
                          "significant": bool(lo[i] > 0 or hi[i] < 0)})

    return {"keys": keys, "F0": F0, "dF": {f"{s}->{t}": v for (t, s), v in dF.items()},
            "negative_dF": {f"{s}->{t}": v for (t, s), v in neg.items()},
            "M": M.tolist(), "Y": Y.tolist(), "potential": dict(zip(keys, c.tolist())),
            "residual_rms": float(np.sqrt(np.nanmean(resid[off] ** 2))),
            "triangles": triangles, "n_triangles": len(tris), "basis_size": len(basis),
            "wald_W": W, "wald_df": rank, "wald_p": p,
            "n_boot_used": int(len(B))}


def report(res, label):
    keys = res["keys"]
    print(f"\n{'=' * 100}\nCYCLE TEST   {label}   n={len(keys)} domains")

    if res["negative_dF"]:
        print(f"\n  *** {len(res['negative_dF'])} NON-POSITIVE SHIFTS -- bigger news than "
              f"asymmetry, and the log statistic is undefined for them:")
        for k, v in res["negative_dF"].items():
            print(f"      {k}: {v:+.5f}")
    else:
        vals = list(res["dF"].values())
        print(f"\n  sign check: all {len(vals)} shifts positive "
              f"(min {min(vals):.4f}, median {statistics.median(vals):.4f}, max {max(vals):.4f})")

    print(f"\n  fitted potential c_X (higher = stronger as a target relative to as a source):")
    for k, v in sorted(res["potential"].items(), key=lambda kv: -kv[1]):
        print(f"    {k:<24}{v:+.4f}")
    print(f"  residual RMS of Y - (c_T - c_S): {res['residual_rms']:.4f}")

    sig = [t for t in res["triangles"] if t["significant"]]
    print(f"\n  triangles: {len(sig)}/{res['n_triangles']} with 95% CI excluding 0 "
          f"(NOT independent -- they share edges)")
    for t in sorted(res["triangles"], key=lambda t: -abs(t["Z"]))[:8]:
        print(f"    {' / '.join(t['domains']):<58}Z={t['Z']:+.3f}  "
              f"[{t['ci_low']:+.3f},{t['ci_high']:+.3f}]" + ("  *" if t["significant"] else ""))

    print(f"\n  GLOBAL TEST (independent cycle basis, {res['basis_size']} cycles)")
    print(f"    Wald W = {res['wald_W']:.2f}   df = {res['wald_df']}   p = {res['wald_p']:.4g}")
    print(f"    -> {'REJECT' if res['wald_p'] < ALPHA else 'cannot reject'} the symmetric-kernel "
          f"prediction curl(Y) = 0")


# ---------------------------------------------------------------- self test

def selftest(n=10, trials=300, n_boot=400):
    """Null calibration: build M from a SYMMETRIC kernel plus noise and confirm the
    Wald test has roughly nominal size. A basis or covariance bug shows up here as
    a wildly wrong rejection rate, which is the easy way to get a spurious result."""
    rng = np.random.default_rng(0)
    keys = [f"d{i}" for i in range(n)]
    rejects, used, n_pref = 0, 0, 500
    for _ in range(trials):
        # Spreads kept tight so every simulated dF sits several SE from zero, which
        # is the regime the design requires. Simulating marginal shifts would only
        # exercise the non-positive guard, not the calibration of the Wald test.
        a = rng.normal(0, 0.15, n)         # per-target link slopes
        b = rng.normal(0, 0.15, n)         # per-source pin sizes
        Ksym = rng.normal(0, 0.15, (n, n))
        Ksym = (Ksym + Ksym.T) / 2         # symmetric kernel -> H0 true
        base = {t: rng.uniform(0.01, 0.05) for t in keys}
        arms = {}
        for i, t in enumerate(keys):
            arms[(t, None)] = rng.normal(base[t], 0.12, n_pref)
            for j, s in enumerate(keys):
                if i == j:
                    continue
                shift = math.exp(a[i] + b[j] + Ksym[i, j]) * 0.08
                arms[(t, s)] = rng.normal(base[t] + shift, 0.12, n_pref)
        try:
            res = cycle_stats(arms, keys, n_boot=n_boot, rng=rng)
        except SystemExit:
            continue  # unusable draw; counted out rather than aborting the sweep
        used += 1
        rejects += res["wald_p"] < ALPHA
    rate = rejects / max(used, 1)
    print(f"\nSELF TEST  symmetric-kernel null, {used}/{trials} usable trials, n={n}")
    print(f"  rejection rate at alpha={ALPHA}: {rate:.3f}  (nominal {ALPHA})")
    print(f"  -> {'OK' if 0.01 <= rate <= 0.15 else 'MISCALIBRATED - do not trust the Wald p'}")
    return rate


# ---------------------------------------------------------------- plot

def stage_plot(res, extras, out_dir):
    """Triangles about 0, the fitted potential, and the pin-strength check.

    extras maps pin -> result dict for the smaller/larger pins on the shared
    subset. The pin panel plots every extra pin against pin 1 on the triangles
    they share, so drift with pin size is visible as departure from the diagonal.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    ncol = 3 if extras else 2
    fig, axes = plt.subplots(1, ncol, figsize=(6.0 * ncol, 8.2),
                             gridspec_kw={"width_ratios": [1.5, 1] + ([1] if extras else [])})

    tri = sorted(res["triangles"], key=lambda t: t["Z"])
    ax = axes[0]
    for i, t in enumerate(tri):
        c = "red" if t["significant"] else "0.6"
        ax.errorbar([t["Z"]], [i], xerr=[[t["Z"] - t["ci_low"]], [t["ci_high"] - t["Z"]]],
                    fmt="o", markersize=2.6, capsize=1.6, color=c, linewidth=0.8)
    ax.axvline(0, color="black", linewidth=1.2)
    ax.set_yticks([])
    ax.set_ylim(-1, len(tri))
    ax.set_xlabel("cycle statistic $Z_{ABC}$ (log units)")
    ax.set_title(f"All {len(tri)} triangles about 0\n"
                 f"Wald W={res['wald_W']:.1f}, df={res['wald_df']}, p={res['wald_p']:.3g}"
                 f"  ->  {'REJECT' if res['wald_p'] < ALPHA else 'cannot reject'}", fontsize=9)

    ax = axes[1]
    pot = sorted(res["potential"].items(), key=lambda kv: kv[1])
    ax.barh(range(len(pot)), [v for _, v in pot], color="tab:blue")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(pot)))
    ax.set_yticklabels([k for k, _ in pot], fontsize=8)
    ax.set_xlabel("$c_X$")
    ax.set_title("Fitted potential\n(where the directionality lives)", fontsize=9)

    if extras:
        ax = axes[2]
        colors = {2: "tab:red", 3: "tab:green"}
        allv = []
        for pin, r2 in sorted(extras.items()):
            shared = {tuple(t["domains"]): t for t in r2["triangles"]}
            xs, ys = [], []
            for t in res["triangles"]:
                k = tuple(t["domains"])
                if k in shared:
                    xs.append(t["Z"])
                    ys.append(shared[k]["Z"])
            allv += xs + ys
            lab = (f"pin {pin}: {PIN_EPOCHS[pin]} ep, lr {PIN_LR[pin]:.0e}"
                   f"  (W={r2['wald_W']:.1f}, p={r2['wald_p']:.2f})")
            ax.scatter(xs, ys, s=34, color=colors.get(pin, "black"), label=lab, zorder=3)
        lim = max(map(abs, allv)) * 1.15 if allv else 1.0
        ax.plot([-lim, lim], [-lim, lim], color="0.4", linestyle="--", linewidth=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color="0.85", linewidth=0.8)
        ax.axvline(0, color="0.85", linewidth=0.8)
        ax.set_xlabel(f"$Z$ at pin 1 ({PIN_EPOCHS[1]} ep, lr {PIN_LR[1]:.0e})")
        ax.set_ylabel("$Z$ at the other pin")
        ax.legend(fontsize=6.5, loc="upper left")
        ax.set_title("Small-shift check\ndrift off the diagonal = second-order\n"
                     "link curvature, not asymmetry", fontsize=9)

    for ax in axes:
        ax.grid(color="0.93", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Cycle (detailed-balance) test for kernel symmetry -- theme {THEME}",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(out_dir, "cycle_test.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="subsets,prefills")
    ap.add_argument("--n-prefills", type=int, default=500)
    ap.add_argument("--n", type=int, default=500, help="stories judged per arm")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--cross-exclude-top", type=int, default=40,
                    help="exclude each other domain's top-K lexicon words from a target's "
                         "eval set; 0 disables cross-domain exclusion entirely")
    ap.add_argument("--no-reuse-adapters", action="store_true",
                    help="retrain every adapter instead of reusing the existing Betrayal LoRAs")
    ap.add_argument("--theme", default="Betrayal", choices=sorted(BLOCKED))
    ap.add_argument("--pin3-lr", type=float, default=None,
                    help="learning rate for the small pin; calibrate per theme, since "
                         "shift magnitudes differ (Betrayal used 1.5e-4 for ~0.72x)")
    ap.add_argument("--root", default=None,
                    help="default cycle_test/ for Betrayal, cycle_test_<theme>/ otherwise")
    ap.add_argument("--pin-domains", default=None,
                    help="comma-separated 5-domain subset for the pin2/pin3 re-runs, "
                         "overriding PIN2_DOMAINS. Needed when a theme's default five "
                         "include domains whose shifts are too small to measure -- a pin "
                         "check on unmeasurable edges tests nothing.")
    ap.add_argument("--cycle-domains", default=None,
                    help="comma-separated subset of DOMAINS to run the cycle statistic on. "
                         "Generation and judging are unaffected -- this only restricts the "
                         "analysis. Use it when a theme's shifts are too small on some "
                         "domains for log dF to be trustworthy; the point of dropping them "
                         "is edge PRECISION, which under the null is independent of the "
                         "cyclic residual being tested.")
    ap.add_argument("--selftest", action="store_true", help="null calibration only")
    args = ap.parse_args()

    configure(args.theme)
    if args.pin3_lr:
        PIN_LR[3] = args.pin3_lr
    if args.pin_domains:
        # Set the module global, the same way --pin3-lr overrides PIN_LR, so every
        # reader (stage_generate, arm_files, the pin report) picks it up at call time.
        global PIN2_DOMAINS
        want = [d.strip() for d in args.pin_domains.split(",") if d.strip()]
        unknown = [d for d in want if d not in DOMAINS]
        if unknown:
            raise SystemExit(f"--pin-domains has domains outside DOMAINS: {unknown}")
        if len(want) != 5:
            raise SystemExit(f"--pin-domains needs exactly 5 domains, got {len(want)}")
        PIN2_DOMAINS = want
    if args.root is None:
        # Betrayal keeps the original path so its completed run is not orphaned.
        args.root = os.path.join(ROOT, "cycle_test" if args.theme == "Betrayal"
                                 else f"cycle_test_{key_of(args.theme)}")

    if args.selftest:
        selftest()
        return

    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in wanted:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}; stages are {STAGES}")
    os.makedirs(args.root, exist_ok=True)
    p1 = paths_for(args.root, 1)
    manifest_path = os.path.join(args.root, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    t0 = time.time()
    print(f"cycle test: {len(DOMAINS)} domains | theme {THEME}\n  -> {args.root}\n")

    if "subsets" in wanted:
        print(f"[subsets] (t+{time.time()-t0:.0f}s)", flush=True)
        stage_subsets(p1)
    if "prefills" in wanted:
        print(f"[prefills] (t+{time.time()-t0:.0f}s)", flush=True)
        y = stage_prefills(p1, args.n_prefills, args.cross_exclude_top)
        manifest["prefill_yields"] = y
        manifest["prefill_md5"] = {
            k: md5(os.path.join(p1["prefills"], f"{k}_prefills.jsonl")) for k in KEYS}
        manifest["cross_exclude_top"] = args.cross_exclude_top
        json.dump(manifest, open(manifest_path, "w"), indent=1)

    adapters = None
    if "train" in wanted or "generate" in wanted:
        print(f"[train] (t+{time.time()-t0:.0f}s)", flush=True)
        adapters, am = resolve_adapters(p1, 1, not args.no_reuse_adapters, args.batch_size)
        manifest["adapters_pin1"] = am
        json.dump(manifest, open(manifest_path, "w"), indent=1)
        seen = collections.Counter(v["md5"] for v in am.values())
        dup = [m for m, c in seen.items() if c > 1]
        if dup:
            raise SystemExit(f"two sources resolved to the same adapter weights {dup}")
    if "generate" in wanted:
        print(f"[generate] (t+{time.time()-t0:.0f}s)", flush=True)
        stage_generate(p1, 1, adapters, args.batch_size)
    if "judge" in wanted:
        print(f"[judge] (t+{time.time()-t0:.0f}s)", flush=True)
        stage_judge(p1, 1, args.workers, args.n)

    # The analysis keyset. Arms are always loaded for every domain that was
    # generated; --cycle-domains narrows only which of them enter the statistic.
    cycle_keys = KEYS
    label1 = "pin 1 (1 epoch)"
    if args.cycle_domains:
        want = [key_of(d.strip()) for d in args.cycle_domains.split(",") if d.strip()]
        unknown = [k for k in want if k not in KEYS]
        if unknown:
            raise SystemExit(f"--cycle-domains has domains that were never run: {unknown}")
        if len(want) < 4:
            raise SystemExit(f"--cycle-domains needs at least 4 domains for a "
                             f"non-trivial cycle space, got {len(want)}")
        cycle_keys = want
        dropped = [k for k in KEYS if k not in want]
        label1 += f"  [{len(want)}/{len(KEYS)} domains; dropped {', '.join(dropped)}]"

    res = res2 = None
    if any(s in wanted for s in ("cycle", "plot")):
        arms = load_arms(p1, 1, KEYS)
        res = cycle_stats(arms, cycle_keys, n_boot=args.n_boot)
        res["cycle_domains"] = cycle_keys
        res["dropped_domains"] = [k for k in KEYS if k not in cycle_keys]
        report(res, label1)
        json.dump(res, open(os.path.join(args.root, "cycle_results_pin1.json"), "w"), indent=1)

    extras = {}
    keys_sub = [key_of(x) for x in PIN2_DOMAINS]
    for pin in EXTRA_PINS:
        out_p = os.path.join(args.root, f"cycle_results_pin{pin}.json")
        if f"pin{pin}" in wanted:
            print(f"\n[pin{pin}] (t+{time.time()-t0:.0f}s)", flush=True)
            pp = paths_for(args.root, pin)
            ap_, am_ = resolve_adapters(pp, pin, False, args.batch_size)
            manifest[f"adapters_pin{pin}"] = am_
            json.dump(manifest, open(manifest_path, "w"), indent=1)
            stage_generate(pp, pin, ap_, args.batch_size)
            stage_judge(pp, pin, args.workers, args.n)
            # Base arms are pin-independent, so pin 1's are reused rather than re-run.
            base1 = {(t, None): load_arms(p1, 1, KEYS)[(t, None)] for t in keys_sub}
            arms_ = load_arms(pp, pin, keys_sub)
            arms_.update(base1)
            r_ = cycle_stats(arms_, keys_sub, base_arms=base1, n_boot=args.n_boot)
            report(r_, f"pin {pin} ({PIN_EPOCHS[pin]} epoch(s), lr {PIN_LR[pin]:.0e}), "
                       f"{len(keys_sub)}-domain subset")
            json.dump(r_, open(out_p, "w"), indent=1)
            extras[pin] = r_
        elif "plot" in wanted and os.path.exists(out_p):
            extras[pin] = json.load(open(out_p))
    res2 = extras

    if "plot" in wanted and res:
        stage_plot(res, res2, os.path.join(args.root, "figures"))

    json.dump(manifest, open(manifest_path, "w"), indent=1)
    print(f"\nall stages complete in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
