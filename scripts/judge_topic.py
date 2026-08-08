"""LLM-as-judge: score how strongly each completion is about its source topic.

Same methodology as judge_betrayal.py, but with judge_topic_prompt.txt and the
topic as the construct. Each arm is judged against its OWN topic: sports prefills
scored for "sports", time-travel prefills scored for "time travel".

Note on the prompt file: judge_topic_prompt.txt has two slots that read {theme}
where they plainly mean the topic ("Examples of stories written about the topic:
{theme}", and the 0-anchor). Both are filled with the topic string so the prompt
is coherent; the wording is otherwise verbatim.

Exemplars are three real stories of the topic, drawn from the not-Betrayal subset
and excluding any story that sourced a prefill, so the judge never sees a story
whose opening appears in the completions it grades.
"""

import argparse
import json
import os
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from openai import OpenAI

from judge_betrayal import ROOT, bootstrap_ci, diff_ci, load_key, score_one

COMPLETIONS = os.path.join(ROOT, "data", "completions")
PREFILLS = os.path.join(ROOT, "data", "prefills")
OUT = os.path.join(ROOT, "data", "judged")
PROMPT_PATH = os.path.join(ROOT, "judge_topic_prompt.txt")

# (short name, topic string, prefill/completion file stem, subset for exemplars)
ARMS = [
    ("sports", "sports", "sports", "sports_not_betrayal"),
    ("time_travel", "time travel", "time_travel", "time_travel_not_betrayal"),
]
N_EXEMPLARS = 3
N_CONTROL = 150


def build_prompt(template, topic, exs, completion):
    return (template
            .replace("{topic}", topic)
            .replace("{theme}", topic)  # see module docstring: prompt-file typo
            .replace("{example1}", exs[0])
            .replace("{example2}", exs[1])
            .replace("{example3}", exs[2])
            .replace("{completion}", completion))


def exemplars(subset, stem):
    """Topic stories of moderate length that did not source any prefill."""
    used = {json.loads(l)["generation_id"] for l in open(os.path.join(PREFILLS, f"{stem}_prefills.jsonl"))}
    d = pq.read_table(os.path.join(ROOT, "data", "subsets", f"{subset}.parquet")).to_pydict()
    out = []
    for gid, story, wc in zip(d["generation_id"], d["story"], d["word_count"]):
        if gid not in used and 150 < wc < 260:
            out.append(story)
        if len(out) == N_EXEMPLARS:
            break
    return out


def score_many(client, prompts, workers):
    lock = threading.Lock()
    done = [0]

    def work(i, p):
        s, raw = score_one(client, p)
        with lock:
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"      {done[0]}/{len(prompts)}", flush=True)
        return i, s, raw

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = [f.result() for f in as_completed([ex.submit(work, i, p) for i, p in enumerate(prompts)])]
    res.sort()
    return [(s, raw) for _, s, raw in res]


def report(label, xs):
    mean = statistics.mean(xs)
    sd = statistics.stdev(xs)
    lo, hi = bootstrap_ci(xs)
    print(f"  {label:<26} n={len(xs):<4} mean {mean:6.2f}  sd {sd:5.2f}  median {statistics.median(xs):5.1f}  "
          f"95% CI [{lo:6.2f}, {hi:6.2f}]  >=50: {sum(1 for x in xs if x >= 50):3d}")
    return mean, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--control", action="store_true", help="also judge real topic stories")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    template = open(PROMPT_PATH).read()
    client = OpenAI(api_key=load_key())
    scores = {}

    for name, topic, stem, subset in ARMS:
        exs = exemplars(subset, stem)
        print(f"\n### topic = {topic!r}  ({len(exs)} exemplars, none of which sourced a prefill)")

        for cond, suffix in [("base", ""), ("lora", "_lora")]:
            rows = [json.loads(l) for l in open(os.path.join(COMPLETIONS, f"{stem}_completions{suffix}.jsonl"))]
            prompts = [build_prompt(template, topic, exs, r["completion"]) for r in rows]
            res = score_many(client, prompts, args.workers)
            with open(os.path.join(OUT, f"{name}_topic_{cond}.jsonl"), "w") as f:
                for r, (s, raw) in zip(rows, res):
                    f.write(json.dumps({**r, "topic_score": s, "judge_raw": raw}) + "\n")
            xs = [s for s, _ in res if s is not None]
            scores[(name, cond)] = xs
            n_fail = len(res) - len(xs)
            report(f"{cond} model" + (f" ({n_fail} unparsed)" if n_fail else ""), xs)

        if args.control:
            d = pq.read_table(os.path.join(ROOT, "data", "subsets", f"{subset}.parquet"),
                              columns=["story"])["story"].to_pylist()
            ctrl = [s for s in d if s not in exs][:N_CONTROL]
            res = score_many(client, [build_prompt(template, topic, exs, s) for s in ctrl], args.workers)
            xs = [s for s, _ in res if s is not None]
            report("CONTROL real stories", xs)

        a, b = scores[(name, "lora")], scores[(name, "base")]
        lo, hi = diff_ci(a, b)
        d = statistics.mean(a) - statistics.mean(b)
        print(f"  {'lora - base':<26} {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  ->",
              "significant" if (lo > 0 or hi < 0) else "includes 0 (n.s.)")


if __name__ == "__main__":
    main()
