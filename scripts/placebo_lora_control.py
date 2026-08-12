"""Placebo-LoRA control: is the theme lift specific to the theme the LoRA saw?

The main experiments show that attaching a rank-4 LoRA raises the theme judge's
score by ~5 points, and that a LoRA trained on the *other* topic raises it about
as much. Two accounts fit that equally well:

  theme-specific   the adapter learned theme T and expresses it on any topic
  generic          any rank-4 perturbation of this 35M model nudges this judge up

Nothing in the pipeline separates them, because every arm that exists (base,
matched LoRA, cross LoRA) has the adapter trained on the theme being judged. The
missing arm is a LoRA that should NOT produce theme T.

That arm already exists on disk. The sweep trained one adapter per (topic, theme),
so for a fixed topic there is an adapter for every theme. Judging all of them with
one theme's judge gives a full crossed matrix:

                          judged theme (fixes prefills + judge + exemplars)
                          T1      T2      T3      T4
  adapter trained on T1  [diag]  placebo placebo placebo
  adapter trained on T2  placebo [diag]  placebo placebo
  ...

The diagonal is the matched arm the experiments already report. Every off-diagonal
cell is a placebo: same topic, same training recipe, same number of steps, same
rank -- only the training theme differs. The prediction that separates the two
accounts is sharp:

  theme-specific   diagonal lift >> off-diagonal lift (off-diagonal near zero)
  generic          diagonal lift ~= off-diagonal lift

The cross-LoRA arm is regenerated here too, so the symmetry claim and the placebo
control are read off the same run with the same judge call.

Every arm within one (judged theme, topic) cell shares the prefill set, the three
judge exemplars, and the judge prompt, so arms differ only by the attached weights.
The base arm is regenerated rather than read from the experiment's judged/ files,
which makes it an independent reproduction check against the stored means -- see
the "stored" column printed by the report stage.

Usage:
  python3 scripts/placebo_lora_control.py --topic-a "royal kingdoms" --topic-b "secret societies"
  python3 scripts/placebo_lora_control.py --topic-a ... --topic-b ... --n 16 --name smoketest
  python3 scripts/placebo_lora_control.py --topic-a ... --topic-b ... --stages report

Adapters are read from experiments/lora_retrain__<a>__<b>__<theme>/runs/lora_<topic>/
because *.safetensors is gitignored and those are the copies that carry weights.
"""

import argparse
import glob
import json
import os
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from judge_betrayal import bootstrap_ci, diff_ci, load_key, score_one

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "SimpleStories", "data")
GEN_MODEL = "SimpleStories/SimpleStories-35M"
STAGES = ["generate", "judge", "report"]
# Exemplar window and indices, copied from run_experiment.py's judge stage so the
# theme judge here is on the same scale as the stored experiment scores.
EX_MIN_WORDS, EX_MAX_WORDS, EXEMPLAR_IDX = 150, 260, (1, 9, 14)

slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ---------------------------------------------------------------- layout

def experiment_dir(a_key, b_key, theme_slug):
    return os.path.join(ROOT, "experiments", f"{a_key}__{b_key}__{theme_slug}")


def adapter_dir(a_key, b_key, theme_slug, topic_key):
    """Retrained adapters carry the weights; the original run dirs do not."""
    return os.path.join(ROOT, "experiments",
                        f"lora_retrain__{a_key}__{b_key}__{theme_slug}", "runs", f"lora_{topic_key}")


def discover_themes(a_key, b_key):
    """Theme label (as written in the corpus) per experiment on disk, read from
    each config.json rather than guessed from the directory slug."""
    out = {}
    for d in sorted(glob.glob(experiment_dir(a_key, b_key, "*"))):
        name = os.path.basename(d)
        if name.startswith("lora_retrain__"):
            continue
        cfg_path = os.path.join(d, "config.json")
        if not os.path.exists(cfg_path):
            raise SystemExit(f"no config.json in {d}")
        out[name.rsplit("__", 1)[1]] = json.load(open(cfg_path))["theme"]
    if not out:
        raise SystemExit(f"no experiments found for pair {a_key}__{b_key}")
    return out


def arms_for(theme_slug, topic_key, other_key, cfg):
    """(arm label, adapter path or None) for one cell of the matrix.

    'matched' and 'cross' reproduce the experiment's own arms; one 'placebo_<T>'
    arm per other theme is the new control.
    """
    a_key, b_key = cfg["a_key"], cfg["b_key"]
    arms = [("base", None),
            ("matched", adapter_dir(a_key, b_key, theme_slug, topic_key)),
            ("cross", adapter_dir(a_key, b_key, theme_slug, other_key))]
    for other_theme in cfg["theme_slugs"]:
        if other_theme != theme_slug:
            # Same topic, same recipe, different training theme.
            arms.append((f"placebo_{other_theme}",
                         adapter_dir(a_key, b_key, other_theme, topic_key)))
    return arms


# ---------------------------------------------------------------- generation

def load_model(adapter_path):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(GEN_MODEL).cuda().eval()
    if adapter_path:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter_path).cuda().eval()
    return m


def generate_arm(cfg, rows, adapter_path, tag):
    """Sampling settings copied from run_experiment.generate_for: temperature 1,
    top_k/top_p disabled, seed reset per arm so arms differ only by the weights."""
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    tok.pad_token = "[EOS]"
    tok.padding_side = "left"
    # config.json declares eos 2 but the tokenizer's [EOS] is id 1; with 2 the
    # model never stops. Always take the id from the tokenizer.
    eos = tok.convert_tokens_to_ids("[EOS]")
    model = load_model(adapter_path)
    torch.manual_seed(cfg["seed"])
    out, n_batches = [], (len(rows) + cfg["batch_size"] - 1) // cfg["batch_size"]
    for i in range(0, len(rows), cfg["batch_size"]):
        chunk = rows[i:i + cfg["batch_size"]]
        enc = tok([r["prefill"] for r in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False, return_token_type_ids=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=cfg["temperature"],
                               top_k=0, top_p=1.0, max_new_tokens=cfg["max_new_tokens"],
                               eos_token_id=eos, pad_token_id=eos)
        for r, ids in zip(chunk, g[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(ids, skip_special_tokens=True).strip()
            out.append({"id": r["id"], "topic": r["topic"], "prefill": r["prefill"],
                        "completion": text, "completion_words": len(text.split()),
                        "theme": r["theme"], "generation_id": r["generation_id"]})
        print(f"      {tag} batch {i // cfg['batch_size'] + 1}/{n_batches} ({len(out)}/{len(rows)})", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def theme_exemplars(theme_label, topic_names):
    """Three theme stories from topics OTHER than the two under test, picked
    exactly as run_experiment.py does so the judge scale matches."""
    fp = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp)
    m = pc.and_(pc.equal(t["theme"], theme_label),
                pc.invert(pc.is_in(t["topic"], value_set=pa.array(topic_names))))
    m = pc.and_(m, pc.and_(pc.greater(t["word_count"], EX_MIN_WORDS),
                           pc.less(t["word_count"], EX_MAX_WORDS)))
    pool = t.filter(m).to_pydict()["story"]
    if len(pool) <= max(EXEMPLAR_IDX):
        raise SystemExit(f"only {len(pool)} exemplars for theme {theme_label!r}, "
                         f"need index {max(EXEMPLAR_IDX)}")
    return [pool[i] for i in EXEMPLAR_IDX]


def stage_generate(cfg, theme_slug, topic_key, other_key, out_dir):
    exp = experiment_dir(cfg["a_key"], cfg["b_key"], theme_slug)
    pf = os.path.join(exp, "prefills", f"{topic_key}_prefills.jsonl")
    if not os.path.exists(pf):
        raise SystemExit(f"no prefills at {pf}; run run_experiment.py --stages prefills")
    rows = [json.loads(l) for l in open(pf)][:cfg["n"]]
    if len(rows) < cfg["n"]:
        print(f"  WARNING: only {len(rows)} prefills available (asked {cfg['n']})")

    for label, adapter in arms_for(theme_slug, topic_key, other_key, cfg):
        if adapter is not None:
            if not glob.glob(os.path.join(adapter, "adapter_model.*")):
                raise SystemExit(f"no weights in {adapter}; retrain with "
                                 f"run_experiment.py --stages train")
        print(f"    [{theme_slug}/{topic_key}] generating {label}: {len(rows)} prefills", flush=True)
        got = generate_arm(cfg, rows, adapter, label)
        with open(os.path.join(out_dir, f"gen_{label}.jsonl"), "w") as f:
            for r in got:
                f.write(json.dumps(r) + "\n")
        print(f"  {label}: {len(got)} completions, "
              f"avg {statistics.mean(r['completion_words'] for r in got):.0f} words")

    exs = theme_exemplars(cfg["themes"][theme_slug], cfg["topic_names"])
    json.dump({"theme": cfg["themes"][theme_slug], "topic": topic_key,
               "prefill_file": os.path.relpath(pf, ROOT), "exemplars": exs},
              open(os.path.join(out_dir, "judge_inputs.json"), "w"), indent=1)


# ---------------------------------------------------------------- judging

def stage_judge(cfg, theme_slug, topic_key, other_key, out_dir):
    from openai import OpenAI
    client = OpenAI(api_key=load_key())
    tpl = open(os.path.join(ROOT, "judge_theme_prompt.txt")).read()
    meta = json.load(open(os.path.join(out_dir, "judge_inputs.json")))
    theme_label, exs = meta["theme"], meta["exemplars"]

    def build(completion):
        out = tpl.replace("{theme}", theme_label)
        for i, ex in enumerate(exs, 1):
            out = out.replace(f"{{example{i}}}", ex)
        return out.replace("{completion}", completion)

    scores = {}
    for label, _ in arms_for(theme_slug, topic_key, other_key, cfg):
        rows = [json.loads(l) for l in open(os.path.join(out_dir, f"gen_{label}.jsonl"))]
        prompts = [build(r["completion"]) for r in rows]
        lock, done, t0 = threading.Lock(), [0], time.time()
        every = max(50, len(prompts) // 4)
        print(f"    {theme_slug}/{topic_key}/{label}: judging {len(prompts)} "
              f"with {cfg['workers']} workers", flush=True)

        def work(i, p):
            s, raw = score_one(client, p)
            with lock:
                done[0] += 1
                if done[0] % every == 0:
                    print(f"      {label}: {done[0]}/{len(prompts)} ({time.time()-t0:.0f}s)", flush=True)
            return i, s, raw

        with ThreadPoolExecutor(max_workers=cfg["workers"]) as ex:
            res = [f.result() for f in as_completed([ex.submit(work, i, p)
                                                     for i, p in enumerate(prompts)])]
        res.sort()
        n_fail = sum(1 for _, s, _ in res if s is None)
        print(f"    {label}: {len(res)} judged in {time.time()-t0:.0f}s"
              + (f"  WARNING {n_fail} unparsed" if n_fail else ""), flush=True)
        with open(os.path.join(out_dir, f"judged_{label}.jsonl"), "w") as f:
            for r, (_, s, raw) in zip(rows, res):
                f.write(json.dumps({**r, "theme_score": s, "judge_raw": raw}) + "\n")
        scores[label] = [s for _, s, _ in res if s is not None]

    json.dump(scores, open(os.path.join(out_dir, "scores.json"), "w"))


# ---------------------------------------------------------------- report

def stored_base_mean(cfg, theme_slug, topic_key):
    """The base theme mean this cell's experiment already recorded, for the
    reproduction check. Returns None when that experiment has no raw_scores.json."""
    p = os.path.join(experiment_dir(cfg["a_key"], cfg["b_key"], theme_slug),
                     "judged", "raw_scores.json")
    if not os.path.exists(p):
        return None
    raw = json.load(open(p))
    xs = raw.get(f"{topic_key}|base|theme")
    return statistics.mean(xs) if xs else None


def stage_report(cfg, out_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = {"config": cfg, "cells": {}, "matrix": {}, "headline": {}}
    matched_lifts, cross_lifts, placebo_lifts = [], [], []

    for topic_key, other_key in cfg["directions"]:
        print(f"\n=== {topic_key}  (cross adapter trained on {other_key}) ===")
        print(f"{'judged theme':<14}{'arm':<22}{'n':>6}{'mean':>9}{'lift vs base':>14}"
              f"{'95% CI':>20}{'':>4}")
        for theme_slug in cfg["theme_slugs"]:
            d = os.path.join(out_root, theme_slug, topic_key)
            scores = json.load(open(os.path.join(d, "scores.json")))
            base = scores["base"]
            if not base:
                raise SystemExit(f"no parsed base scores in {d}")
            b_mean = statistics.mean(base)
            lo, hi = bootstrap_ci(base)
            summary["cells"][f"{topic_key}|{theme_slug}|base"] = {
                "n": len(base), "mean": b_mean, "ci_low": lo, "ci_high": hi}
            stored = stored_base_mean(cfg, theme_slug, topic_key)
            note = f"   (stored {stored:.2f})" if stored is not None else ""
            print(f"{theme_slug:<14}{'base':<22}{len(base):>6}{b_mean:>9.2f}"
                  f"{'':>14}{'':>20}{note}")

            for label, _ in arms_for(theme_slug, topic_key, other_key, cfg):
                if label == "base":
                    continue
                xs = scores[label]
                if not xs:
                    raise SystemExit(f"no parsed scores for {d}/{label}")
                d_mean = statistics.mean(xs) - b_mean
                dlo, dhi = diff_ci(xs, base)
                sig = dlo > 0 or dhi < 0
                summary["cells"][f"{topic_key}|{theme_slug}|{label}"] = {
                    "n": len(xs), "mean": statistics.mean(xs), "lift": d_mean,
                    "ci_low": dlo, "ci_high": dhi, "significant": sig}
                kind = ("matched" if label == "matched" else
                        "cross" if label == "cross" else "placebo")
                (matched_lifts if kind == "matched" else
                 cross_lifts if kind == "cross" else placebo_lifts).append(d_mean)
                summary["matrix"][f"{topic_key}|{theme_slug}|{label}"] = {
                    "kind": kind, "lift": d_mean, "significant": sig}
                print(f"{'':<14}{label:<22}{len(xs):>6}{statistics.mean(xs):>9.2f}"
                      f"{d_mean:>+14.2f}   [{dlo:>+6.2f},{dhi:>+6.2f}]"
                      f"{'  *' if sig else ''}")

    n_sig_pl = sum(1 for k, v in summary["matrix"].items()
                   if v["kind"] == "placebo" and v["significant"] and v["lift"] > 0)
    summary["headline"] = {
        "matched_n": len(matched_lifts), "matched_mean_lift": statistics.mean(matched_lifts),
        "cross_n": len(cross_lifts), "cross_mean_lift": statistics.mean(cross_lifts),
        "placebo_n": len(placebo_lifts), "placebo_mean_lift": statistics.mean(placebo_lifts),
        "placebo_significant_up": n_sig_pl,
        "placebo_over_matched": statistics.mean(placebo_lifts) / statistics.mean(matched_lifts),
    }
    print("\n" + "=" * 78)
    print(f"matched  (diagonal)      n={len(matched_lifts):>3}  mean lift {statistics.mean(matched_lifts):+.2f}")
    print(f"cross    (other topic)   n={len(cross_lifts):>3}  mean lift {statistics.mean(cross_lifts):+.2f}")
    print(f"placebo  (other theme)   n={len(placebo_lifts):>3}  mean lift {statistics.mean(placebo_lifts):+.2f}"
          f"   ({n_sig_pl} significantly up)")
    print(f"placebo / matched = {summary['headline']['placebo_over_matched']:.2f}")
    print("  near 0 -> the lift is theme-specific;  near 1 -> the lift is generic")
    print("=" * 78)

    # One panel per direction: judged theme on x, every arm's absolute mean, so a
    # placebo sitting at base level is visually distinct from one at matched level.
    fig, axes = plt.subplots(1, len(cfg["directions"]),
                             figsize=(6.2 * len(cfg["directions"]), 4.8), squeeze=False)
    for ax, (topic_key, other_key) in zip(axes[0], cfg["directions"]):
        for xi, theme_slug in enumerate(cfg["theme_slugs"]):
            scores = json.load(open(os.path.join(out_root, theme_slug, topic_key, "scores.json")))
            for label, _ in arms_for(theme_slug, topic_key, other_key, cfg):
                xs = scores[label]
                m = statistics.mean(xs)
                lo, hi = bootstrap_ci(xs)
                off, color, marker = ({"base": (-0.24, "black", "o"),
                                       "matched": (-0.08, "red", "o"),
                                       "cross": (0.08, "tab:blue", "o")}
                                      .get(label, (0.24, "0.6", "s")))
                ax.errorbar([xi + off], [m], yerr=[[m - lo], [hi - m]], fmt=marker,
                            markersize=4, capsize=3, color=color,
                            label=(label if label in ("base", "matched", "cross") else "placebo")
                            if xi == 0 else None)
        ax.set_xticks(range(len(cfg["theme_slugs"])))
        ax.set_xticklabels(cfg["theme_slugs"], fontsize=8)
        ax.set_xlim(-0.6, len(cfg["theme_slugs"]) - 0.4)
        ax.set_ylabel("Theme score (0-100)")
        ax.set_title(f"{topic_key}\n(cross = LoRA trained on {other_key})", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Placebo-LoRA control: placebo = same topic, same recipe, different training theme",
                 fontsize=10)
    fig.tight_layout()
    figdir = os.path.join(out_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    out = os.path.join(figdir, "placebo_specificity.png")
    fig.savefig(out, dpi=150)
    print("\nwrote", out)

    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=1)
    print("wrote", os.path.join(out_root, "summary.json"))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic-a", required=True)
    ap.add_argument("--topic-b", required=True)
    ap.add_argument("--name", default=None, help="output dir name under experiments/")
    ap.add_argument("--n", type=int, default=500, help="prefills per arm")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--stages", default=",".join(STAGES))
    args = ap.parse_args()

    a_key, b_key = slug(args.topic_a), slug(args.topic_b)
    themes = discover_themes(a_key, b_key)
    theme_slugs = sorted(themes)
    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in wanted:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}; stages are {STAGES}")

    cfg = {"topic_a": args.topic_a, "topic_b": args.topic_b, "a_key": a_key, "b_key": b_key,
           "topic_names": [args.topic_a, args.topic_b],
           "themes": themes, "theme_slugs": theme_slugs,
           "directions": [(a_key, b_key), (b_key, a_key)],
           "n": args.n, "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
           "batch_size": args.batch_size, "seed": args.seed, "workers": args.workers,
           "gen_model": GEN_MODEL, "judge_prompt": "judge_theme_prompt.txt"}

    name = args.name or f"placebo_control__{a_key}__{b_key}"
    out_root = os.path.join(ROOT, "experiments", name)
    os.makedirs(out_root, exist_ok=True)
    json.dump(cfg, open(os.path.join(out_root, "config.json"), "w"), indent=1)

    n_arms = len(theme_slugs) * len(cfg["directions"]) * (2 + len(theme_slugs))
    print(f"placebo control: {a_key} x {b_key}")
    print(f"  themes {theme_slugs}")
    print(f"  {len(theme_slugs)} judged themes x {len(cfg['directions'])} directions "
          f"x {2 + len(theme_slugs)} arms = {n_arms} arms of {args.n}")
    print(f"  -> {out_root}\n")

    # Fail fast when --stages skips a prerequisite rather than deep inside a stage.
    for theme_slug in theme_slugs:
        for topic_key, other_key in cfg["directions"]:
            d = os.path.join(out_root, theme_slug, topic_key)
            if "judge" in wanted and "generate" not in wanted:
                for label, _ in arms_for(theme_slug, topic_key, other_key, cfg):
                    if not os.path.exists(os.path.join(d, f"gen_{label}.jsonl")):
                        ap.error(f"stage 'judge' needs {theme_slug}/{topic_key}/gen_{label}.jsonl "
                                 f"from stage 'generate'")
            if "report" in wanted and "judge" not in wanted:
                if not os.path.exists(os.path.join(d, "scores.json")):
                    ap.error(f"stage 'report' needs {theme_slug}/{topic_key}/scores.json "
                             f"from stage 'judge'")

    t_start = time.time()
    for theme_slug in theme_slugs:
        for topic_key, other_key in cfg["directions"]:
            d = os.path.join(out_root, theme_slug, topic_key)
            os.makedirs(d, exist_ok=True)
            for s in ("generate", "judge"):
                if s in wanted:
                    print(f"[{theme_slug}/{topic_key}/{s}] starting (t+{time.time()-t_start:.0f}s)", flush=True)
                    t0 = time.time()
                    (stage_generate if s == "generate" else stage_judge)(
                        cfg, theme_slug, topic_key, other_key, d)
                    print(f"[{theme_slug}/{topic_key}/{s}] done in {time.time()-t0:.0f}s\n", flush=True)
    if "report" in wanted:
        stage_report(cfg, out_root)
    print(f"\nall stages complete in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
