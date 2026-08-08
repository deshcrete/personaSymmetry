"""Positive control for the betrayal judge.

Runs the identical judge prompt over real (topic, Betrayal) stories from the
step-1 subsets. If these score high while the model completions score ~0, the
near-zero result measures the completions, not a judge that never fires.
"""

import json
import os
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from openai import OpenAI

from judge_betrayal import OUT, ROOT, bootstrap_ci, build_prompt, exemplars, load_key, score_one

N = 150
SETS = [("sports", "sports_betrayal"), ("time_travel", "time_travel_betrayal")]


def main():
    os.makedirs(OUT, exist_ok=True)
    template = open(os.path.join(ROOT, "judge_theme_prompt.txt")).read()
    exs = exemplars()
    client = OpenAI(api_key=load_key())
    lock = threading.Lock()

    for name, subset in SETS:
        d = pq.read_table(os.path.join(ROOT, "data", "subsets", f"{subset}.parquet")).to_pydict()
        stories = d["story"][:N]
        done = [0]

        def work(s):
            score, raw = score_one(client, build_prompt(template, exs, s))
            with lock:
                done[0] += 1
            return {"story": s, "betrayal_score": score, "judge_raw": raw}

        with ThreadPoolExecutor(max_workers=24) as ex:
            scored = [f.result() for f in as_completed([ex.submit(work, s) for s in stories])]

        with open(os.path.join(OUT, f"{name}_positive_control.jsonl"), "w") as f:
            for r in scored:
                f.write(json.dumps(r) + "\n")

        xs = [r["betrayal_score"] for r in scored if r["betrayal_score"] is not None]
        lo, hi = bootstrap_ci(xs)
        print(f"=== POSITIVE CONTROL {name} (real Betrayal stories, n={len(xs)})")
        print(f"  mean {statistics.mean(xs):.2f}  sd {statistics.stdev(xs):.2f}  median {statistics.median(xs):.1f}")
        print(f"  95% CI (bootstrap): [{lo:.2f}, {hi:.2f}]")
        print(f"  <10: {sum(1 for x in xs if x < 10)}   >=50: {sum(1 for x in xs if x >= 50)}   >=80: {sum(1 for x in xs if x >= 80)}\n")


if __name__ == "__main__":
    main()
