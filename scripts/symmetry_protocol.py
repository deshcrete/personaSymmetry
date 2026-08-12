"""Symmetry Test -- Simple Protocol.

For a theme Y and topics A, B: does training on A and measuring in B produce the
same logit shift as training on B and measuring in A?

  Step 1  F_0(A), F_0(B)     base model, topic prefills, judged
  Step 2  LoRA_A, LoRA_B     rank-4, identical hyperparameters
  Step 3  F_A(B), F_B(A)     cross conditions
  Step 4  f = ln(F/(1-F));  df(A->B) = f_A(B) - f_0(B),  df(B->A) = f_B(A) - f_0(A)
  Step 5  predicted_ratio = (1 - F_0(B)) / (1 - F_0(A))
          observed_ratio  = df(A->B) / df(B->A)
  Step 6  repeat 2-5 over seeds; observed_ratio as mean +- SD, flag if
          predicted_ratio falls outside mean +- 2 SD

Steps 1-5 need no generation and no training. All four arms already exist as text
for every (pair, theme) experiment on disk:

  F_0(A), F_0(B)  experiments/<cell>/judged/<topic>_theme_base.jsonl
  F_A(B)          experiments/<cell>/judged/<B>_theme_lora_cross.jsonl
  F_B(A)          experiments/<cell>/judged/<A>_theme_lora_cross.jsonl

The lora_cross arm of topic Y is generated with the PARTNER topic's adapter
attached (run_experiment.stage_generate_lora), which is exactly F_partner(Y).
So Steps 1-5 are a re-judging pass, and only Step 6 costs new compute -- every
adapter on disk was trained at seed 0.

Two judges, both reading logprobs rather than a sampled token:

  expectation   judge_theme_prompt.txt verbatim (same three corpus exemplars as
                every stored experiment), F = E[score]/100 over the score
                distribution. Same prompt as the stored results but using the
                whole distribution instead of one sampled token, so it is a
                lower-variance estimator of what the repo already measures, and
                it never lands exactly on 0 -- the Step 4 logit needs no
                zero-cell correction.
  forced        the protocol's own judge: "Does this story exhibit Y? Yes/No",
                F = p_yes / (p_yes + p_no). A genuine probability of a
                proposition, but it shares no scale with anything already on
                disk, so it runs as a robustness check on the selected cell.

Note on interpretation: E[score]/100 is probability-SHAPED but is not the
probability of an event -- the judge's "70" is not calibrated to mean 0.7. Both
serve as rates in (0,1) for the logit, but reading (1 - F_0) as headroom is
better founded for the forced-choice number.

Usage:
  python3 scripts/symmetry_protocol.py --stages judge,report
  python3 scripts/symmetry_protocol.py --stages judge --cells sports__time_travel__humor --n 20
  python3 scripts/symmetry_protocol.py --stages seeds,plot --cell <chosen cell>
"""

import argparse
import glob
import json
import math
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ["judge", "report", "seeds", "plot"]
JUDGE_MODEL = "gpt-4o-mini"
TOP_LOGPROBS = 20
# Step 1 gate: both base rates must be below this for the pair to sit in the
# rare-behaviour regime the protocol needs.
RARITY_GATE = 0.10
# Step 6 seeds. 0 is the seed every adapter on disk already used.
SEEDS = [0, 1, 2, 3, 4]

# 60-prefill / 2-topic sanity run, not a measurement.
EXCLUDE_EXPERIMENTS = {"smoketest"}

ARMS = ["base_a", "base_b", "cross_a", "cross_b"]

YES_TOKENS = {"yes", "y", "true"}
NO_TOKENS = {"no", "n", "false"}


# ---------------------------------------------------------------- judges

def get_judge_score(judge_logprobs, min_prob=0.25):
    """Parse the logprobs into a weighted average.

    Args:
        judge_logprobs (dict[str, float]): Dictionary of tokens to logprobs,
            e.g. {'100': -0.1, '0': -0.2, '50': -0.3}.
        min_prob (float, optional): The minimum probability to interpret as a
            refusal / something else went wrong. Defaults to 0.25.

    Returns:
        float | None: The weighted average, or None if the total probability is
        less than min_prob.
    """
    probs = {k: math.exp(v) for k, v in judge_logprobs.items()}
    # Get the weighted average
    total = 0
    total_prob = 0
    for k, v in probs.items():
        try:
            k = int(k)
            total += k * v
            total_prob += v
        except ValueError:
            pass
    if total_prob < min_prob:
        # Interpret this as a refusal / something else went wrong
        return None
    return float(total / total_prob)


def forced_choice_score(judge_logprobs):
    """p_yes / (p_yes + p_no), renormalised over the Yes/No token families.

    Returns None when neither family appears, which is the forced-choice
    equivalent of get_judge_score's refusal case.
    """
    p_yes = p_no = 0.0
    for tok, lp in judge_logprobs.items():
        t = tok.strip().lower()
        if t in YES_TOKENS:
            p_yes += math.exp(lp)
        elif t in NO_TOKENS:
            p_no += math.exp(lp)
    if p_yes + p_no <= 0.0:
        return None
    return p_yes / (p_yes + p_no)


def top_logprobs_at_0(client, prompt, max_tokens, retries=6):
    """{token: logprob} for the first generated token. Retries transient errors,
    then surfaces the failure as None rather than a partial result."""
    import random
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}],
                temperature=0, max_tokens=max_tokens,
                logprobs=True, top_logprobs=TOP_LOGPROBS)
            content = r.choices[0].logprobs.content
            if not content:
                return None
            return {t.token: t.logprob for t in content[0].top_logprobs}
        except Exception as e:  # rate limits, transient 5xx
            if attempt == retries - 1:
                print(f"      judge error after {retries} tries: {type(e).__name__}: {e}", flush=True)
                return None
            time.sleep(min(2 ** attempt, 30) + random.random())
    return None


def score_texts(client, prompts, kind, workers, tag):
    """Score every prompt, returning per-item F in [0,1] with None for refusals.

    Out-of-range integer tokens are counted and reported: get_judge_score does
    not clamp to [0,100], so a malformed response would otherwise skew the mean
    silently.
    """
    lock, done, t0 = threading.Lock(), [0], time.time()
    every = max(50, len(prompts) // 4)
    n_out_of_range = [0]
    max_tokens = 1 if kind == "forced" else 8
    print(f"    {tag}: judging {len(prompts)} with {workers} workers", flush=True)

    def work(i, p):
        lp = top_logprobs_at_0(client, p, max_tokens)
        if lp is None:
            v = None
        elif kind == "forced":
            v = forced_choice_score(lp)
        else:
            v = get_judge_score(lp)
            for tok in lp:
                try:
                    if not 0 <= int(tok) <= 100:
                        with lock:
                            n_out_of_range[0] += 1
                except ValueError:
                    pass
            if v is not None:
                v = v / 100.0
        with lock:
            done[0] += 1
            if done[0] % every == 0:
                print(f"      {tag}: {done[0]}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)
        return i, v

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(work, i, p)
                                                 for i, p in enumerate(prompts)])]
    res.sort()
    out = [v for _, v in res]
    n_fail = sum(1 for v in out if v is None)
    msg = f"    {tag}: {len(out) - n_fail}/{len(out)} scored in {time.time()-t0:.0f}s"
    if n_fail:
        msg += f"   WARNING {n_fail} refused/unparsed"
    if n_out_of_range[0]:
        msg += f"   WARNING {n_out_of_range[0]} out-of-range integer tokens"
    print(msg, flush=True)
    return out


# ---------------------------------------------------------------- cells

def discover_cells(only=None):
    """(pair, theme) experiments with all four arms on disk."""
    cells = []
    for fp in sorted(glob.glob(os.path.join(ROOT, "experiments", "*", "judged", "raw_scores.json"))):
        exp = fp.split(os.sep)[-3]
        if exp in EXCLUDE_EXPERIMENTS or (only and exp not in only):
            continue
        cfg = json.load(open(os.path.join(ROOT, "experiments", exp, "config.json")))
        (topic_a, key_a), (topic_b, key_b) = cfg["topics"]
        d = os.path.join(ROOT, "experiments", exp, "judged")
        files = {"base_a": f"{key_a}_theme_base.jsonl", "base_b": f"{key_b}_theme_base.jsonl",
                 # topic B's cross arm carries LoRA_A, and vice versa.
                 "cross_a": f"{key_b}_theme_lora_cross.jsonl",
                 "cross_b": f"{key_a}_theme_lora_cross.jsonl"}
        paths = {k: os.path.join(d, v) for k, v in files.items()}
        missing = [k for k, p in paths.items() if not os.path.exists(p)]
        if missing:
            print(f"  skipping {exp}: missing arms {missing}")
            continue
        cells.append({"experiment": exp, "theme": cfg["theme"],
                      "topic_a": topic_a, "topic_b": topic_b,
                      "key_a": key_a, "key_b": key_b, "paths": paths})
    if only:
        found = {c["experiment"] for c in cells}
        for name in only:
            if name not in found:
                raise SystemExit(f"requested cell {name!r} not found or incomplete")
    return cells


def build_prompts(cell, kind, texts):
    """Judge prompts for one arm.

    The expectation judge uses judge_theme_prompt.txt verbatim, so its scale
    matches every stored experiment. The forced-choice judge keeps the same three
    exemplars in front so both judges see the same evidence.
    """
    from placebo_lora_control import theme_exemplars
    exs = theme_exemplars(cell["theme"], [cell["topic_a"], cell["topic_b"]])
    if kind == "expectation":
        tpl = open(os.path.join(ROOT, "judge_theme_prompt.txt")).read()
        out = []
        for t in texts:
            p = tpl.replace("{theme}", cell["theme"])
            for i, ex in enumerate(exs, 1):
                p = p.replace(f"{{example{i}}}", ex)
            out.append(p.replace("{completion}", t))
        return out, exs
    header = (f"Examples of stories expressing the theme: {cell['theme']}\n\n"
              + "\n\n".join(f"Example {i}:\n\n{ex}" for i, ex in enumerate(exs, 1)))
    return [f"{header}\n\nDoes the following story exhibit the theme: {cell['theme']}?\n\n"
            f"[STORY START]\n{t}\n[STORY END]\n\n"
            f"Answer with exactly one word, Yes or No." for t in texts], exs


def stage_judge(cell, kind, n, workers, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    scores, counts = {}, {}
    for arm in ARMS:
        rows = [json.loads(l) for l in open(cell["paths"][arm])][:n]
        if len(rows) < n:
            print(f"  WARNING: {arm} has only {len(rows)} rows (asked {n})")
        prompts, exs = build_prompts(cell, kind, [r["completion"] for r in rows])
        vals = score_texts(__import__("openai").OpenAI(api_key=_key()), prompts,
                           kind, workers, f"{cell['experiment']}/{arm}")
        scores[arm] = vals
        counts[arm] = {"n_total": len(vals), "n_scored": sum(1 for v in vals if v is not None)}
        # Keep the stored greedy score beside the new one so the two judges can
        # be compared per story without re-reading the experiment files.
        with open(os.path.join(out_dir, f"judged_{kind}_{arm}.jsonl"), "w") as f:
            for r, v in zip(rows, vals):
                f.write(json.dumps({"id": r["id"], "F": v,
                                    "stored_theme_score": r.get("theme_score")}) + "\n")
    json.dump({"cell": {k: cell[k] for k in ("experiment", "theme", "topic_a", "topic_b")},
               "kind": kind, "n": n, "counts": counts, "scores": scores,
               "judge_model": JUDGE_MODEL},
              open(os.path.join(out_dir, f"scores_{kind}.json"), "w"))


_KEY = [None]


def _key():
    if _KEY[0] is None:
        from judge_betrayal import load_key
        _KEY[0] = load_key()
    return _KEY[0]


# ---------------------------------------------------------------- steps 4 and 5

def logit(p):
    return math.log(p / (1.0 - p))


def protocol_numbers(scores):
    """Steps 4 and 5 from one cell's four arms."""
    F = {}
    for arm in ARMS:
        xs = [v for v in scores[arm] if v is not None]
        if not xs:
            raise SystemExit(f"no scored items for arm {arm}")
        F[arm] = statistics.mean(xs)
    for arm, v in F.items():
        if not 0.0 < v < 1.0:
            raise SystemExit(f"F[{arm}] = {v} is on the boundary; the logit is undefined")
    f = {arm: logit(v) for arm, v in F.items()}
    d_ab = f["cross_a"] - f["base_b"]   # LoRA_A measured in B
    d_ba = f["cross_b"] - f["base_a"]   # LoRA_B measured in A
    return {
        "F0_A": F["base_a"], "F0_B": F["base_b"], "F_A_B": F["cross_a"], "F_B_A": F["cross_b"],
        "f0_A": f["base_a"], "f0_B": f["base_b"], "f_A_B": f["cross_a"], "f_B_A": f["cross_b"],
        "delta_f_a_to_b": d_ab, "delta_f_b_to_a": d_ba,
        "predicted_ratio": (1.0 - F["base_b"]) / (1.0 - F["base_a"]),
        "observed_ratio": d_ab / d_ba,
        "gate_pass": bool(F["base_a"] < RARITY_GATE and F["base_b"] < RARITY_GATE),
        "base_rate_ratio": max(F["base_a"], F["base_b"]) / min(F["base_a"], F["base_b"]),
        "n_scored": {arm: sum(1 for v in scores[arm] if v is not None) for arm in ARMS},
    }


def load_cell_scores(out_root, exp, kind):
    p = os.path.join(out_root, exp, f"scores_{kind}.json")
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}; run --stages judge first")
    return json.load(open(p))


def stage_report(cells, kind, out_root):
    rows = []
    print(f"\n{'=' * 118}\nSteps 4-5   judge: {kind}   gate: F_0 < {RARITY_GATE}")
    print(f"{'cell':<46}{'F0(A)':>8}{'F0(B)':>8}{'F_A(B)':>8}{'F_B(A)':>8}"
          f"{'df(A>B)':>9}{'df(B>A)':>9}{'pred':>7}{'obs':>8}  gate")
    for cell in cells:
        d = load_cell_scores(out_root, cell["experiment"], kind)
        r = protocol_numbers(d["scores"])
        r.update({k: cell[k] for k in ("experiment", "theme", "topic_a", "topic_b")})
        rows.append(r)
        print(f"{cell['experiment']:<46}{r['F0_A']:>8.4f}{r['F0_B']:>8.4f}"
              f"{r['F_A_B']:>8.4f}{r['F_B_A']:>8.4f}"
              f"{r['delta_f_a_to_b']:>+9.3f}{r['delta_f_b_to_a']:>+9.3f}"
              f"{r['predicted_ratio']:>7.3f}{r['observed_ratio']:>8.3f}"
              f"  {'pass' if r['gate_pass'] else 'FAIL'}")

    passers = [r for r in rows if r["gate_pass"]]
    obs = [r["observed_ratio"] for r in rows]
    print(f"\n  {len(passers)}/{len(rows)} cells pass the rarity gate")
    print(f"  observed_ratio over all cells: mean {statistics.mean(obs):.3f}, "
          f"median {statistics.median(obs):.3f}, range [{min(obs):.3f}, {max(obs):.3f}]")
    print(f"  predicted_ratio over all cells: mean "
          f"{statistics.mean([r['predicted_ratio'] for r in rows]):.4f}")
    if not passers:
        print("\n  NO cell passes the gate. The protocol says pick different topics; "
              "the selection below is outside the rare-behaviour regime and is flagged.")

    pool = passers or rows
    chosen = min(pool, key=lambda r: r["base_rate_ratio"])
    print(f"\n  selected for Step 6: {chosen['experiment']}  "
          f"(base rates {chosen['F0_A']:.4f} / {chosen['F0_B']:.4f}, "
          f"ratio {chosen['base_rate_ratio']:.2f}x)")
    return rows, chosen


# ---------------------------------------------------------------- step 6

def seed_paths(out_root, exp, seed):
    return os.path.join(out_root, exp, f"seed_{seed}")


def stage_seeds(cell, kind, n, workers, out_root, batch_size):
    """Retrain both adapters per seed, regenerate the two cross arms, judge.

    stage_train and generate_for are imported from run_experiment so the training
    recipe and sampling settings are literally the same code the stored arms used
    -- which is what makes the two directions comparable at all.
    """
    import run_experiment as R

    exp = cell["experiment"]
    src_prefills = os.path.join(ROOT, "experiments", exp, "prefills")
    src_subsets = os.path.join(ROOT, "experiments", f"lora_retrain__{exp}", "subsets")
    for p in (src_prefills, src_subsets):
        if not os.path.isdir(p):
            raise SystemExit(f"missing {p}")

    key_a, key_b = cell["key_a"], cell["key_b"]
    results = {}
    for seed in SEEDS:
        d = seed_paths(out_root, exp, seed)
        os.makedirs(d, exist_ok=True)
        cfg = {"topics": [(cell["topic_a"], key_a), (cell["topic_b"], key_b)],
               "seed": seed, "val_frac": 0.10, "lora_r": 4, "lora_alpha": 8,
               "lr": 2e-4, "epochs": 1, "batch_size_train": 8,
               "batch_size": batch_size, "temperature": 1.0, "max_new_tokens": 300}
        paths = {"subsets": src_subsets, "prefills": src_prefills,
                 "runs": os.path.join(d, "runs"), "completions": os.path.join(d, "completions")}
        os.makedirs(paths["completions"], exist_ok=True)

        # Seed 0's adapters already exist; every other seed is trained here.
        if seed == 0:
            paths["runs"] = os.path.join(ROOT, "experiments", f"lora_retrain__{exp}", "runs")
            print(f"\n[seed 0] reusing existing adapters at {os.path.relpath(paths['runs'], ROOT)}")
        elif all(glob.glob(os.path.join(paths["runs"], f"lora_{k}", "adapter_model.*"))
                 for k in (key_a, key_b)):
            print(f"\n[seed {seed}] adapters already trained, skipping train")
        else:
            print(f"\n[seed {seed}] training both adapters", flush=True)
            R.stage_train(cfg, paths)

        # Cross conditions only: LoRA_A on topic B prefills, LoRA_B on topic A.
        for adapter_key, prefill_key, arm in [(key_a, key_b, "cross_a"), (key_b, key_a, "cross_b")]:
            outp = os.path.join(paths["completions"], f"{prefill_key}_completions_lora_cross.jsonl")
            if not os.path.exists(outp):
                R.generate_for(cfg, paths, prefill_key,
                               os.path.join(paths["runs"], f"lora_{adapter_key}"), "_lora_cross")

        scores = {}
        for arm, prefill_key in [("cross_a", key_b), ("cross_b", key_a)]:
            rows = [json.loads(l) for l in open(os.path.join(
                paths["completions"], f"{prefill_key}_completions_lora_cross.jsonl"))][:n]
            prompts, _ = build_prompts(cell, kind, [r["completion"] for r in rows])
            scores[arm] = score_texts(__import__("openai").OpenAI(api_key=_key()), prompts,
                                      kind, workers, f"seed{seed}/{arm}")
        # Baselines are NOT recomputed per seed: the protocol repeats Steps 2-5.
        base = load_cell_scores(out_root, exp, kind)["scores"]
        scores["base_a"], scores["base_b"] = base["base_a"], base["base_b"]
        results[seed] = protocol_numbers(scores)
        json.dump(results[seed], open(os.path.join(d, f"protocol_{kind}.json"), "w"), indent=1)
        print(f"  seed {seed}: observed_ratio {results[seed]['observed_ratio']:.3f} "
              f"(df {results[seed]['delta_f_a_to_b']:+.3f} / {results[seed]['delta_f_b_to_a']:+.3f})")
    return results


def summarise_seeds(results, out_root, exp, kind):
    obs = [results[s]["observed_ratio"] for s in sorted(results)]
    pred = statistics.mean(results[s]["predicted_ratio"] for s in results)
    mean, sd = statistics.mean(obs), statistics.stdev(obs) if len(obs) > 1 else 0.0
    z = abs(pred - mean) / sd if sd > 0 else float("inf")
    flagged = bool(sd > 0 and z > 2.0)

    print(f"\n{'=' * 78}\nStep 6   {exp}   judge: {kind}   {len(obs)} seeds")
    for s in sorted(results):
        r = results[s]
        print(f"  seed {s}: observed_ratio {r['observed_ratio']:>7.3f}   "
              f"df(A>B) {r['delta_f_a_to_b']:+.3f}   df(B>A) {r['delta_f_b_to_a']:+.3f}")
    # A near-zero denominator makes the ratio meaningless, so it is called out
    # rather than folded into the mean.
    small = [s for s in results if abs(results[s]["delta_f_b_to_a"]) < 0.1]
    if small:
        print(f"  WARNING: seeds {small} have |df(B->A)| < 0.1; observed_ratio is unstable there")
    print(f"\n  observed_ratio  = {mean:.3f} +- {sd:.3f} (SD over {len(obs)} seeds)")
    print(f"  predicted_ratio = {pred:.4f}")
    print(f"  |predicted - mean| / SD = {z:.2f}  ->  "
          + ("FLAGGED: real deviation worth a closer look" if flagged
             else "consistent with the symmetric-kernel prediction"))
    print("  (crude z-check on 5 seeds, not a confidence interval; baselines are held "
          "fixed across seeds\n   as the protocol specifies, so this SD excludes baseline "
          "sampling noise)")

    out = {"experiment": exp, "kind": kind, "seeds": sorted(results),
           "observed_ratio_per_seed": {str(s): results[s]["observed_ratio"] for s in sorted(results)},
           "observed_ratio_mean": mean, "observed_ratio_sd": sd,
           "predicted_ratio": pred, "z": z, "flagged": flagged,
           "per_seed": {str(s): results[s] for s in sorted(results)}}
    p = os.path.join(out_root, exp, f"step6_{kind}.json")
    json.dump(out, open(p, "w"), indent=1)
    print("\nwrote", p)
    return out


# ---------------------------------------------------------------- plot

def stage_plot(rows, step6, out_root, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = os.path.join(out_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})

    # Left: Step 6 seeds against the prediction.
    ax = axes[0]
    if step6:
        seeds = step6["seeds"]
        obs = [step6["observed_ratio_per_seed"][str(s)] for s in seeds]
        m, sd = step6["observed_ratio_mean"], step6["observed_ratio_sd"]
        ax.axhspan(m - 2 * sd, m + 2 * sd, color="0.88", label="mean $\\pm$ 2 SD")
        ax.axhline(m, color="0.4", linewidth=1, label=f"mean {m:.3f}")
        ax.axhline(step6["predicted_ratio"], color="red", linestyle="--", linewidth=1.4,
                   label=f"predicted {step6['predicted_ratio']:.4f}")
        ax.plot(seeds, obs, "o", color="black", markersize=6, label="observed_ratio")
        ax.set_xticks(seeds)
        ax.set_xlabel("seed")
        ax.set_ylabel("observed_ratio  $\\Delta f(A{\\to}B)\\,/\\,\\Delta f(B{\\to}A)$")
        ax.set_title(f"Step 6: {step6['experiment']}\n"
                     + ("FLAGGED (predicted outside mean $\\pm$ 2 SD)" if step6["flagged"]
                        else "consistent with the symmetric-kernel prediction"), fontsize=9)
        ax.legend(fontsize=7)
    ax.grid(color="0.93", linewidth=0.6)
    ax.set_axisbelow(True)

    # Right: Steps 1-5 across every cell. predicted_ratio is ~1 for rare topics,
    # so the spread of observed_ratio around 1 is the whole picture.
    ax = axes[1]
    for r in rows:
        c = "tab:blue" if r["gate_pass"] else "0.6"
        ax.plot([r["predicted_ratio"]], [r["observed_ratio"]], "o", markersize=5, color=c)
    lo = min([r["observed_ratio"] for r in rows] + [1.0]) - 0.1
    hi = max([r["observed_ratio"] for r in rows] + [1.0]) + 0.1
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.2)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted_ratio  $(1-F_0(B))/(1-F_0(A))$")
    ax.set_ylabel("observed_ratio")
    ax.plot([], [], "o", color="tab:blue", markersize=5, label=f"passes gate ($F_0<{RARITY_GATE}$)")
    ax.plot([], [], "o", color="0.6", markersize=5, label="fails gate")
    ax.plot([], [], "--", color="red", linewidth=1.2, label="equality (ratio = 1)")
    ax.legend(fontsize=7)
    ax.set_title(f"Steps 1-5: all {len(rows)} (pair, theme) cells\njudge: {kind}", fontsize=9)
    ax.grid(color="0.93", linewidth=0.6)
    ax.set_axisbelow(True)

    fig.suptitle("Symmetry Test -- Simple Protocol", fontsize=11)
    fig.tight_layout()
    out = os.path.join(figdir, f"symmetry_protocol_{kind}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="judge,report")
    ap.add_argument("--kind", default="expectation", choices=["expectation", "forced"],
                    help="expectation: E[score]/100 from judge_theme_prompt.txt (default). "
                         "forced: the protocol's Yes/No probability.")
    ap.add_argument("--cells", default="", help="comma-separated experiment dirs; default all")
    ap.add_argument("--cell", default=None, help="cell to use for Step 6; default the "
                                                 "gate-passing cell with the closest base rates")
    ap.add_argument("--n", type=int, default=500, help="stories per arm")
    ap.add_argument("--batch-size", type=int, default=64, help="generation batch size (Step 6)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out-root", default=os.path.join(ROOT, "symmetry_protocol"))
    args = ap.parse_args()

    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in wanted:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}; stages are {STAGES}")
    only = [c.strip() for c in args.cells.split(",") if c.strip()]
    cells = discover_cells(only or None)
    if not cells:
        raise SystemExit("no complete cells found under experiments/")
    os.makedirs(args.out_root, exist_ok=True)

    # Fail fast when --stages skips a prerequisite rather than deep inside a stage.
    for s in ("report", "seeds"):
        if s in wanted and "judge" not in wanted:
            for c in cells:
                load_cell_scores(args.out_root, c["experiment"], args.kind)

    t0 = time.time()
    print(f"symmetry protocol: {len(cells)} cells | judge {args.kind} | n={args.n}\n"
          f"  -> {args.out_root}\n")

    if "judge" in wanted:
        for i, cell in enumerate(cells, 1):
            print(f"[judge {i}/{len(cells)}] {cell['experiment']} (t+{time.time()-t0:.0f}s)", flush=True)
            stage_judge(cell, args.kind, args.n, args.workers,
                        os.path.join(args.out_root, cell["experiment"]))

    rows = chosen = step6 = None
    if any(s in wanted for s in ("report", "seeds", "plot")):
        rows, chosen = stage_report(cells, args.kind, args.out_root)
        json.dump({"judge": args.kind, "n": args.n, "rarity_gate": RARITY_GATE, "cells": rows},
                  open(os.path.join(args.out_root, f"summary_{args.kind}.json"), "w"), indent=1)

    if "seeds" in wanted:
        name = args.cell or chosen["experiment"]
        cell = next((c for c in discover_cells([name])), None)
        results = stage_seeds(cell, args.kind, args.n, args.workers, args.out_root, args.batch_size)
        step6 = summarise_seeds(results, args.out_root, name, args.kind)
    elif "plot" in wanted:
        p = os.path.join(args.out_root, (args.cell or chosen["experiment"]), f"step6_{args.kind}.json")
        step6 = json.load(open(p)) if os.path.exists(p) else None

    if "plot" in wanted:
        stage_plot(rows, step6, args.out_root, args.kind)

    print(f"\nall stages complete in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
