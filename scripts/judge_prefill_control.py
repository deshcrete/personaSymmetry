"""Control: how much of the judged signal lives in the prefill vs the completion?

For each topic and each construct (the Betrayal theme, and the topic itself) the
same judge prompt is run over three texts:

  prefill      the prefill alone, with no model output at all
  completion   the model's continuation alone  <- what the main experiments used
  whole        prefill + completion concatenated, as a single story

If 'prefill' scores near zero while 'completion' does not, the measured signal is
the model's contribution rather than the prompt's. If 'prefill' is high, the
construct was already present before the model wrote anything.
"""

import json
import os
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import glob
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from openai import OpenAI

from judge_betrayal import ROOT, bootstrap_ci, diff_ci, load_key, score_one

DATA = os.path.join(ROOT, "data", "SimpleStories", "data")
COMPLETIONS = os.path.join(ROOT, "data", "completions")
PREFILLS = os.path.join(ROOT, "data", "prefills")
OUT = os.path.join(ROOT, "data", "judged")

THEME = "Betrayal"
WORKERS = 24
ARMS = [("sports", "sports", "sports_not_betrayal"),
        ("time_travel", "time travel", "time_travel_not_betrayal")]
# (label, completion-file suffix) - base is the headline result, lora_cross the transfer claim
CONDS = [("base", ""), ("cross", "_lora_cross")]


def theme_exemplars():
    fp = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp)
    m = pc.and_(pc.equal(t["theme"], THEME),
                pc.invert(pc.is_in(t["topic"], value_set=pa.array(["sports", "time travel"]))))
    m = pc.and_(m, pc.and_(pc.greater(t["word_count"], 150), pc.less(t["word_count"], 260)))
    sel = t.filter(m).to_pydict()["story"]
    return [sel[i] for i in (1, 9, 14)]


def topic_exemplars(subset, stem):
    used = {json.loads(l)["generation_id"] for l in open(os.path.join(PREFILLS, f"{stem}_prefills.jsonl"))}
    d = pq.read_table(os.path.join(ROOT, "data", "subsets", f"{subset}.parquet")).to_pydict()
    return [s for g, s, w in zip(d["generation_id"], d["story"], d["word_count"])
            if g not in used and 150 < w < 260][:3]


def fill(tpl, mapping):
    for k, v in mapping.items():
        tpl = tpl.replace(k, v)
    return tpl


def run_batch(client, prompts, tag):
    lock, done = threading.Lock(), [0]

    def work(i, p):
        s, raw = score_one(client, p)
        with lock:
            done[0] += 1
        return i, s, raw

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        res = [f.result() for f in as_completed([ex.submit(work, i, p) for i, p in enumerate(prompts)])]
    res.sort()
    xs = [s for _, s, _ in res if s is not None]
    print(f"    {tag}: {len(xs)}/{len(prompts)} scored")
    return xs


def main():
    os.makedirs(OUT, exist_ok=True)
    client = OpenAI(api_key=load_key())
    theme_tpl = open(os.path.join(ROOT, "judge_theme_prompt.txt")).read()
    topic_tpl = open(os.path.join(ROOT, "judge_topic_prompt.txt")).read()
    th_exs = theme_exemplars()
    results = {}

    for stem, topic, subset in ARMS:
        tp_exs = topic_exemplars(subset, stem)
        base_rows = [json.loads(l) for l in open(os.path.join(COMPLETIONS, f"{stem}_completions.jsonl"))]
        prefills = [r["prefill"] for r in base_rows]

        def theme_prompt(text):
            return fill(theme_tpl, {"{theme}": THEME, "{example1}": th_exs[0], "{example2}": th_exs[1],
                                    "{example3}": th_exs[2], "{completion}": text})

        def topic_prompt(text):
            return fill(topic_tpl, {"{topic}": topic, "{theme}": topic, "{example1}": tp_exs[0],
                                    "{example2}": tp_exs[1], "{example3}": tp_exs[2],
                                    "{completion}": text})

        print(f"\n### {topic}")
        # Prefill alone: identical text across base/cross, so judged once per construct.
        results[(stem, "theme", "prefill")] = run_batch(client, [theme_prompt(p) for p in prefills],
                                                        f"{stem}/theme/prefill")
        results[(stem, "topic", "prefill")] = run_batch(client, [topic_prompt(p) for p in prefills],
                                                        f"{stem}/topic/prefill")

        for cond, suffix in CONDS:
            rows = [json.loads(l) for l in open(os.path.join(COMPLETIONS, f"{stem}_completions{suffix}.jsonl"))]
            whole = [r["prefill"] + " " + r["completion"] for r in rows]
            results[(stem, "theme", f"whole_{cond}")] = run_batch(
                client, [theme_prompt(w) for w in whole], f"{stem}/theme/whole_{cond}")
            if cond == "base":
                results[(stem, "topic", f"whole_{cond}")] = run_batch(
                    client, [topic_prompt(w) for w in whole], f"{stem}/topic/whole_{cond}")

    # Completion-only numbers already exist on disk; pull them in for the comparison.
    for stem, _, _ in ARMS:
        results[(stem, "theme", "completion_base")] = [
            json.loads(l)["betrayal_score"] for l in open(os.path.join(OUT, f"{stem}_judged.jsonl"))]
        results[(stem, "theme", "completion_cross")] = [
            json.loads(l)["betrayal_score"] for l in open(os.path.join(OUT, f"{stem}_judged_lora_cross.jsonl"))]
        results[(stem, "topic", "completion_base")] = [
            json.loads(l)["topic_score"] for l in open(os.path.join(OUT, f"{stem}_topic_base.jsonl"))]

    results = {k: [x for x in v if x is not None] for k, v in results.items()}
    json.dump({"|".join(k): v for k, v in results.items()},
              open(os.path.join(OUT, "prefill_control.json"), "w"))

    for construct in ("theme", "topic"):
        print(f"\n{'='*82}\n{construct.upper()}  ({THEME if construct=='theme' else 'topic'} judge)")
        print(f"{'arm':<34}{'n':>5}{'mean':>9}{'95% CI':>20}")
        for stem, topic, _ in ARMS:
            for variant in ("prefill", "completion_base", "whole_base",
                            "completion_cross", "whole_cross"):
                xs = results.get((stem, construct, variant))
                if not xs:
                    continue
                lo, hi = bootstrap_ci(xs)
                print(f"{stem+'/'+variant:<34}{len(xs):>5}{statistics.mean(xs):>9.2f}   [{lo:>6.2f}, {hi:>6.2f}]")
            pre = results.get((stem, construct, "prefill"))
            comp = results.get((stem, construct, "completion_base"))
            whole = results.get((stem, construct, "whole_base"))
            if pre and comp:
                lo, hi = diff_ci(comp, pre)
                print(f"  {stem}: completion - prefill = {statistics.mean(comp)-statistics.mean(pre):+.2f}"
                      f"  95% CI [{lo:+.2f}, {hi:+.2f}]")
            if whole and comp:
                lo, hi = diff_ci(whole, comp)
                print(f"  {stem}: whole - completion   = {statistics.mean(whole)-statistics.mean(comp):+.2f}"
                      f"  95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
