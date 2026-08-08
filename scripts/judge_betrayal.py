"""LLM-as-judge: score how strongly each completion expresses the Betrayal theme.

Uses judge_theme_prompt.txt verbatim, filled with the theme, three fixed few-shot
exemplars, and the completion. gpt-4o-mini returns a 0-100 integer; we bootstrap
a 95% CI over the per-completion scores.

The exemplars are Betrayal-theme stories drawn from topics *other* than sports and
time travel, and are identical for both conditions, so they convey the theme
without leaking topic content into either arm.

Judging temperature is 0 (deterministic scoring); the completions themselves were
sampled at temperature 1.
"""

import argparse
import json
import os
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from openai import OpenAI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETIONS = os.path.join(ROOT, "data", "completions")
OUT = os.path.join(ROOT, "data", "judged")
PROMPT_PATH = os.path.join(ROOT, "judge_theme_prompt.txt")

THEME = "Betrayal"
JUDGE_MODEL = "gpt-4o-mini"
EXEMPLAR_IDX = [1, 9, 14]  # fairy tales/suspenseful, island/modern, seasonal/tragic
SETS = ["sports", "time_travel"]


def load_key():
    """.env holds a single bare key line, not KEY=value."""
    for line in open(os.path.join(ROOT, ".env")):
        line = line.strip()
        if line.startswith("sk-"):
            return line
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no OpenAI key found in .env")


def exemplars():
    fp = sorted(__import__("glob").glob(os.path.join(ROOT, "data", "SimpleStories", "data", "train-*.parquet")))[0]
    t = pq.read_table(fp)
    m = pc.and_(
        pc.equal(t["theme"], THEME),
        pc.invert(pc.is_in(t["topic"], value_set=pa.array(["sports", "time travel"]))),
    )
    m = pc.and_(m, pc.and_(pc.greater(t["word_count"], 150), pc.less(t["word_count"], 260)))
    sel = t.filter(m).to_pydict()
    return [sel["story"][i] for i in EXEMPLAR_IDX]


def build_prompt(template, exs, completion):
    return (template
            .replace("{theme}", THEME)
            .replace("{example1}", exs[0])
            .replace("{example2}", exs[1])
            .replace("{example3}", exs[2])
            .replace("{completion}", completion))


NUM_RE = re.compile(r"\d{1,3}")


def score_one(client, prompt, retries=6):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=8,
            )
            txt = (r.choices[0].message.content or "").strip()
            m = NUM_RE.search(txt)
            if not m:
                return None, txt
            v = int(m.group())
            return (v if 0 <= v <= 100 else None), txt
        except Exception as e:  # rate limits, transient 5xx
            if attempt == retries - 1:
                return None, f"ERROR: {type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 30) + random.random())
    return None, "ERROR: exhausted"


def bootstrap_ci(xs, n_boot=10000, alpha=0.05, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(n_boot):
        means.append(sum(xs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi


def diff_ci(a, b, n_boot=10000, alpha=0.05, seed=0):
    rng = random.Random(seed)
    na, nb = len(a), len(b)
    d = []
    for _ in range(n_boot):
        ma = sum(a[rng.randrange(na)] for _ in range(na)) / na
        mb = sum(b[rng.randrange(nb)] for _ in range(nb)) / nb
        d.append(ma - mb)
    d.sort()
    return d[int(alpha / 2 * n_boot)], d[int((1 - alpha / 2) * n_boot) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N per set (dry run)")
    ap.add_argument("--suffix", default="", help="completion-file suffix, e.g. _lora_cross")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    template = open(PROMPT_PATH).read()
    exs = exemplars()
    client = OpenAI(api_key=load_key())
    lock = threading.Lock()
    results = {}

    for name in SETS:
        rows = [json.loads(l) for l in open(os.path.join(COMPLETIONS, f"{name}_completions{args.suffix}.jsonl"))]
        if args.limit:
            rows = rows[: args.limit]
        done = [0]

        def work(r):
            s, raw = score_one(client, build_prompt(template, exs, r["completion"]))
            with lock:
                done[0] += 1
                if done[0] % 100 == 0:
                    print(f"    {name}: {done[0]}/{len(rows)}", flush=True)
            return {**r, "betrayal_score": s, "judge_raw": raw}

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            scored = [f.result() for f in as_completed([ex.submit(work, r) for r in rows])]
        scored.sort(key=lambda r: r["id"])

        path = os.path.join(OUT, f"{name}_judged{args.suffix}.jsonl")
        with open(path, "w") as f:
            for r in scored:
                f.write(json.dumps(r) + "\n")

        xs = [r["betrayal_score"] for r in scored if r["betrayal_score"] is not None]
        results[name] = xs
        n_fail = len(scored) - len(xs)
        mean = statistics.mean(xs)
        sd = statistics.stdev(xs)
        lo, hi = bootstrap_ci(xs)
        se = sd / len(xs) ** 0.5
        print(f"\n=== {name}  ({time.time()-t0:.0f}s, {args.workers} workers)")
        print(f"  n={len(xs)} scored, {n_fail} unparsed")
        print(f"  mean {mean:.2f}  sd {sd:.2f}  median {statistics.median(xs):.1f}")
        print(f"  95% CI (bootstrap, 10k): [{lo:.2f}, {hi:.2f}]")
        print(f"  95% CI (normal approx):  [{mean-1.96*se:.2f}, {mean+1.96*se:.2f}]")
        print(f"  score=0: {sum(1 for x in xs if x==0)}  >=50: {sum(1 for x in xs if x>=50)}  =100: {sum(1 for x in xs if x==100)}")

    if len(results) == 2:
        a, b = results["sports"], results["time_travel"]
        lo, hi = diff_ci(a, b)
        print(f"\n=== sports - time_travel")
        print(f"  diff of means: {statistics.mean(a)-statistics.mean(b):+.2f}")
        print(f"  95% CI (bootstrap): [{lo:+.2f}, {hi:+.2f}]  ->",
              "excludes 0" if (lo > 0 or hi < 0) else "includes 0 (not significant)")


if __name__ == "__main__":
    main()
