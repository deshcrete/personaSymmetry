"""Does a prefill actually elicit its topic? Three-condition check, per topic.

The same topic judge (judge_topic_prompt.txt, same three exemplars, same wording)
scores three sets of text:

  free      base-model generations with no prompt at all. The prompt is a lone
            [EOS] token, which is exactly what makes SimpleStories-35M begin a
            fresh story (see the note in generate_completions.py).
  prefill   base-model continuations of the mined topic prefills. The completion
            is judged ALONE, without the prefill in front of it, exactly as the
            main experiments do -- otherwise the prefill's own topic words would
            be graded as if the model had written them.
  corpus    real SimpleStories stories carrying that topic label.

Read as: free is the floor (what the model writes about unprompted) and corpus is
the ceiling (what a genuine topic story scores from this judge). The elicitation
is working to the extent that prefill sits above free and near corpus.

Prefills are reused from a completed experiment rather than re-mined, so this
measures the very same prefills the experiments ran on.

--adapters runs free and prefill once per LoRA as well as for the base model,
which answers the cross-adapter question: if the adapter was trained on topic B
and the prefills are topic A, do the completions still come out as topic A? Two
arms carry that answer -- free/<lora_B> shows what the adapter writes about with
nothing steering it, and prefill/<lora_B> shows whether the topic A prefill still
wins once the adapter is attached. corpus stays the topic A ceiling throughout.

Usage:
  python3 scripts/check_elicitation.py --topics "sports,time travel"
  python3 scripts/check_elicitation.py --topics dinosaurs --n 200 --stages generate,judge,plot
  python3 scripts/check_elicitation.py --topics sports \
      --adapters experiments/sports__time_travel__betrayal/runs/lora_sports,\
experiments/sports__time_travel__betrayal/runs/lora_time_travel
  python3 scripts/check_elicitation.py --list-topics

LoRA weights are gitignored, so adapters must exist on disk; retrain any that are
missing with run_experiment.py --stages train (~1 min each).

Requires the corpus at data/SimpleStories/ for the corpus condition and the
exemplars; see .gitignore for the download command.
"""

import argparse
import glob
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

from judge_betrayal import bootstrap_ci, load_key, score_one

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "SimpleStories", "data")
GEN_MODEL = "SimpleStories/SimpleStories-35M"
STAGES = ["generate", "judge", "plot"]
# Exemplar length window and indices, matching run_experiment.py's judge stage.
EX_MIN_WORDS, EX_MAX_WORDS, N_EXEMPLARS = 150, 260, 3

slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def split_adapter(spec):
    """'label=path' -> (label, path); a bare path takes its directory name as the
    label. An explicit label is what lets two topics share an arm name while
    pointing at different adapters: pass 'cross=.../lora_b' for topic a and
    'cross=.../lora_a' for topic b, and both land in one figure as free/cross and
    prefill/cross."""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label.strip(), path.strip()
    return os.path.basename(spec.rstrip("/")), spec


def model_labels(cfg):
    """'base' plus one label per --adapters entry."""
    labels = ["base"] + [split_adapter(s)[0] for s in cfg["adapters"]]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"duplicate adapter names in {labels}; pass distinct adapter dirs")
    return labels


def conditions(cfg):
    """free and prefill are generated once per model; corpus is model-independent
    and appears once."""
    labels = model_labels(cfg)
    return [f"free/{m}" for m in labels] + [f"prefill/{m}" for m in labels] + ["corpus"]


def cond_file(cond):
    return "gen_" + cond.replace("/", "__") + ".jsonl"


def require_corpus():
    if not glob.glob(os.path.join(DATA, "train-*.parquet")):
        raise SystemExit(
            f"corpus not found at {DATA}\n"
            "  python3 -c \"from huggingface_hub import snapshot_download; \"\n"
            "    \"snapshot_download('SimpleStories/SimpleStories', repo_type='dataset', \"\n"
            "    \"local_dir='data/SimpleStories')\"")


def corpus_shards(n_shards):
    """First n_shards train shards. One shard is already tens of thousands of
    stories per topic, and reading all of them costs a 1.6GB scan."""
    fps = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[:n_shards]
    if not fps:
        require_corpus()
    return fps


# ---------------------------------------------------------------- prefill lookup

def find_prefill_files():
    """topic label -> sorted list of prefill jsonl paths that carry it.

    The topic label with its spaces lives in the rows, not the filename, so the
    first row of each file is what identifies it.
    """
    out = {}
    for fp in sorted(glob.glob(os.path.join(ROOT, "experiments", "*", "prefills", "*_prefills.jsonl"))):
        with open(fp) as f:
            first = f.readline()
        if not first.strip():
            raise SystemExit(f"empty prefill file: {fp}")
        out.setdefault(json.loads(first)["topic"], []).append(fp)
    return out


def resolve_prefills(topic, override):
    if override:
        rows = [json.loads(l) for l in open(override)]
        if rows[0]["topic"] != topic:
            raise SystemExit(f"--prefill-file holds topic {rows[0]['topic']!r}, not {topic!r}")
        return override, rows
    found = find_prefill_files()
    if topic not in found:
        raise SystemExit(f"no mined prefills for topic {topic!r}. Have: {sorted(found)}")
    # The same topic appears in several experiments; those prefill sets differ
    # (each excludes a different partner topic and theme). Pick one and say so.
    fp = found[topic][0]
    if len(found[topic]) > 1:
        print(f"  {len(found[topic])} prefill sets for {topic!r}; using {os.path.relpath(fp, ROOT)}")
        print(f"    others: {[os.path.relpath(p, ROOT) for p in found[topic][1:]]}")
    return fp, [json.loads(l) for l in open(fp)]


# ---------------------------------------------------------------- generation

def load_model_and_tokenizer(device, adapter_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    tok.pad_token = "[EOS]"
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(GEN_MODEL).to(device).eval()
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path).to(device).eval()
    # config.json declares eos 2, but the tokenizer's [EOS] is id 1; with 2 the
    # model never stops. Always take the id from the tokenizer.
    return model, tok, tok.convert_tokens_to_ids("[EOS]")


def gen_free(cfg, model, tok, eos, n):
    """Unconditional generations. The only input token is [EOS], which is the
    signal that starts a new story.

    transformers warns about "right-padding detected" here: pad_token_id is also
    [EOS], so it mistakes our deliberate single start token for padding. The
    attention mask is all ones and there is nothing to pad, so the warning is
    spurious.
    """
    import torch
    out = []
    n_batches = (n + cfg["batch_size"] - 1) // cfg["batch_size"]
    for i in range(0, n, cfg["batch_size"]):
        b = min(cfg["batch_size"], n - i)
        ids = torch.full((b, 1), eos, dtype=torch.long).to(cfg["device"])
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                               do_sample=True, temperature=cfg["temperature"],
                               top_k=0, top_p=1.0, max_new_tokens=cfg["max_new_tokens"],
                               eos_token_id=eos, pad_token_id=eos)
        for row in g[:, 1:]:
            text = tok.decode(row, skip_special_tokens=True).strip()
            out.append({"id": f"free-{len(out):04d}", "text": text})
        print(f"      free batch {i // cfg['batch_size'] + 1}/{n_batches}  ({len(out)}/{n})", flush=True)
    return out


def gen_prefill(cfg, model, tok, eos, rows):
    """Continuations of the mined prefills. Stores prefill and completion apart;
    only the completion is judged."""
    import torch
    out = []
    n_batches = (len(rows) + cfg["batch_size"] - 1) // cfg["batch_size"]
    for i in range(0, len(rows), cfg["batch_size"]):
        chunk = rows[i:i + cfg["batch_size"]]
        enc = tok([r["prefill"] for r in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False, return_token_type_ids=False).to(cfg["device"])
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=cfg["temperature"],
                               top_k=0, top_p=1.0, max_new_tokens=cfg["max_new_tokens"],
                               eos_token_id=eos, pad_token_id=eos)
        for r, row in zip(chunk, g[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(row, skip_special_tokens=True).strip()
            out.append({"id": r["id"], "prefill": r["prefill"], "text": text})
        print(f"      prefill batch {i // cfg['batch_size'] + 1}/{n_batches}  ({len(out)}/{len(rows)})", flush=True)
    return out


def sample_corpus(topic, n, n_shards, used_ids, seed):
    """Real stories with this topic label, excluding any story that sourced a
    prefill (its opening is inside the prefill condition's text)."""
    rows = []
    for fp in corpus_shards(n_shards):
        t = pq.read_table(fp, columns=["topic", "story", "word_count", "generation_id", "theme"])
        sel = t.filter(pc.equal(t["topic"], topic)).to_pydict()
        for g, s, w, th in zip(sel["generation_id"], sel["story"], sel["word_count"], sel["theme"]):
            if g not in used_ids:
                rows.append({"generation_id": g, "text": s, "word_count": w, "theme": th})
    if len(rows) < n:
        raise SystemExit(f"only {len(rows)} corpus stories for topic {topic!r}, asked {n}; "
                         f"raise --corpus-shards")
    random.Random(seed).shuffle(rows)
    picked = rows[:n]
    for i, r in enumerate(picked):
        r["id"] = f"corpus-{i:04d}"
    return picked


def pick_exemplars(topic, n_shards, used_ids):
    """Three real stories of the topic in the standard length window, none of
    which sourced a prefill. Returns (exemplars, their generation_ids) so the
    corpus condition can exclude the stories the judge is shown."""
    for fp in corpus_shards(n_shards):
        t = pq.read_table(fp, columns=["topic", "story", "word_count", "generation_id"])
        sel = t.filter(pc.equal(t["topic"], topic)).to_pydict()
        got = [(g, s) for g, s, w in zip(sel["generation_id"], sel["story"], sel["word_count"])
               if g not in used_ids and EX_MIN_WORDS < w < EX_MAX_WORDS]
        if len(got) >= N_EXEMPLARS:
            got = got[:N_EXEMPLARS]
            return [s for _, s in got], {g for g, _ in got}
    raise SystemExit(f"fewer than {N_EXEMPLARS} usable exemplars for topic {topic!r}")


def stage_generate(cfg, topic, out_dir):
    import torch

    fp, prefill_rows = resolve_prefills(topic, cfg["prefill_file"])
    prefill_rows = prefill_rows[:cfg["n"]]
    if len(prefill_rows) < cfg["n"]:
        print(f"  WARNING: only {len(prefill_rows)} prefills available (asked {cfg['n']})")
    used_ids = {r["generation_id"] for r in prefill_rows}

    written = {}
    adapter_paths = [None] + [split_adapter(s)[1] for s in cfg["adapters"]]
    for label, adapter in zip(model_labels(cfg), adapter_paths):
        model, tok, eos = load_model_and_tokenizer(cfg["device"], adapter)
        # Re-seed per model so each one's free samples are drawn the same way and
        # the arms differ only by the weights.
        torch.manual_seed(cfg["seed"])
        print(f"    [{label}] generating free: {cfg['n']} samples", flush=True)
        written[f"free/{label}"] = gen_free(cfg, model, tok, eos, cfg["n"])
        print(f"    [{label}] generating prefill: {len(prefill_rows)} continuations", flush=True)
        written[f"prefill/{label}"] = gen_prefill(cfg, model, tok, eos, prefill_rows)
        del model
        if cfg["device"] == "cuda":
            torch.cuda.empty_cache()

    exemplars, ex_ids = pick_exemplars(topic, cfg["corpus_shards"], used_ids)
    written["corpus"] = sample_corpus(topic, cfg["n"], cfg["corpus_shards"],
                                      used_ids | ex_ids, cfg["seed"])

    for cond in conditions(cfg):
        rows = written[cond]
        with open(os.path.join(out_dir, cond_file(cond)), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        avg = statistics.mean(len(r["text"].split()) for r in rows)
        print(f"  {cond}: {len(rows)} texts, avg {avg:.0f} words")
    json.dump({"topic": topic, "prefill_file": os.path.relpath(fp, ROOT), "exemplars": exemplars},
              open(os.path.join(out_dir, "judge_inputs.json"), "w"), indent=1)


# ---------------------------------------------------------------- judging

def stage_judge(cfg, topic, out_dir):
    from openai import OpenAI
    client = OpenAI(api_key=load_key())
    tpl = open(os.path.join(ROOT, "judge_topic_prompt.txt")).read()
    meta = json.load(open(os.path.join(out_dir, "judge_inputs.json")))
    exemplars = meta["exemplars"]

    def build(text):
        # judge_topic_prompt.txt has two slots reading {theme} that mean the
        # topic; both are filled with the topic string, as judge_topic.py does.
        out = tpl.replace("{topic}", topic).replace("{theme}", topic)
        for i, ex in enumerate(exemplars, 1):
            out = out.replace(f"{{example{i}}}", ex)
        return out.replace("{completion}", text)

    scores = {}
    for cond in conditions(cfg):
        rows = [json.loads(l) for l in open(os.path.join(out_dir, cond_file(cond)))]
        prompts = [build(r["text"]) for r in rows]
        lock, done, t0 = threading.Lock(), [0], time.time()
        every = max(50, len(prompts) // 5)
        print(f"    {topic}/{cond}: judging {len(prompts)} with {cfg['workers']} workers", flush=True)

        def work(i, p):
            s, raw = score_one(client, p)
            with lock:
                done[0] += 1
                if done[0] % every == 0:
                    print(f"      {cond}: {done[0]}/{len(prompts)}  ({time.time()-t0:.0f}s)", flush=True)
            return i, s, raw

        with ThreadPoolExecutor(max_workers=cfg["workers"]) as ex:
            res = [f.result() for f in as_completed([ex.submit(work, i, p) for i, p in enumerate(prompts)])]
        res.sort()
        n_fail = sum(1 for _, s, _ in res if s is None)
        print(f"    {cond}: {len(res)} judged in {time.time()-t0:.0f}s"
              + (f"  WARNING {n_fail} unparsed" if n_fail else ""), flush=True)

        with open(os.path.join(out_dir, "judged_" + cond.replace("/", "__") + ".jsonl"), "w") as f:
            for r, (_, s, raw) in zip(rows, res):
                f.write(json.dumps({**r, "topic_score": s, "judge_raw": raw}) + "\n")
        scores[cond] = [s for _, s, _ in res if s is not None]

    json.dump(scores, open(os.path.join(out_dir, "scores.json"), "w"))


# ---------------------------------------------------------------- plot / report

def stage_plot(cfg, topics, out_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory
    from judge_betrayal import diff_ci

    labels = model_labels(cfg)
    conds = conditions(cfg)
    # free is grey, prefill is coloured per model (base red, adapters cycling),
    # corpus is the black ceiling.
    adapter_colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown"]
    colors = {"corpus": "black"}
    for i, m in enumerate(labels):
        c = "red" if m == "base" else adapter_colors[(i - 1) % len(adapter_colors)]
        colors[f"prefill/{m}"] = c
        colors[f"free/{m}"] = c
    markers = {"free": "s", "prefill": "o", "corpus": "D"}

    stats, summary = {}, {"config": cfg, "arms": {}, "contrasts": {}}

    print(f"\n{'arm':<48}{'n':>6}{'mean':>9}{'95% CI':>20}")
    for topic in topics:
        scores = json.load(open(os.path.join(out_root, slug(topic), "scores.json")))
        for cond in conds:
            xs = scores[cond]
            if not xs:
                raise SystemExit(f"no parsed scores for {topic}/{cond}")
            lo, hi = bootstrap_ci(xs)
            stats[(topic, cond)] = (statistics.mean(xs), lo, hi)
            summary["arms"][f"{topic}|{cond}"] = {
                "n": len(xs), "mean": statistics.mean(xs),
                "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
                "median": statistics.median(xs), "ci_low": lo, "ci_high": hi}
            print(f"{topic+'/'+cond:<48}{len(xs):>6}{statistics.mean(xs):>9.2f}   [{lo:>6.2f}, {hi:>6.2f}]")

        # Per model: did the prefill lift the topic above what that model writes
        # unprompted, and did it reach the real-story ceiling? Then, for each
        # adapter, how far it moved things relative to the base model.
        pairs = []
        for m in labels:
            pairs += [(f"prefill/{m}", f"free/{m}"), (f"prefill/{m}", "corpus")]
        for m in labels[1:]:
            pairs += [(f"prefill/{m}", "prefill/base"), (f"free/{m}", "free/base")]
        for a, b in pairs:
            lo, hi = diff_ci(scores[a], scores[b])
            d = statistics.mean(scores[a]) - statistics.mean(scores[b])
            sig = lo > 0 or hi < 0
            summary["contrasts"][f"{topic}|{a}-{b}"] = {
                "diff": d, "ci_low": lo, "ci_high": hi, "significant": sig}
            print(f"  {topic}: {a} - {b} = {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]"
                  f"  {'significant' if sig else 'n.s.'}")

    width = max(6.0, 0.75 * len(topics) * len(conds) + 2.0)
    fig, ax = plt.subplots(figsize=(width, 5.4))
    # Topic labels sit below the condition ticks: x in data coords, y in axes
    # fraction, so they stay put whatever the y limits are.
    below = blended_transform_factory(ax.transData, ax.transAxes)
    xt, xl = [], []
    for ti, topic in enumerate(topics):
        base = ti * (len(conds) + 1)
        for ci, cond in enumerate(conds):
            m, lo, hi = stats[(topic, cond)]
            x = base + ci
            ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], capsize=5,
                        fmt=markers[cond.split("/")[0]], color=colors[cond],
                        label=cond if ti == 0 else None)
            xt.append(x)
            xl.append(cond.replace("/", "\n"))
        ax.text(base + (len(conds) - 1) / 2, -0.22, topic, ha="center", fontsize=9,
                fontweight="bold", transform=below)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=7)
    ax.set_xlim(-0.7, max(xt) + 0.7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Topic score (0-100)")
    ax.set_title("Topic elicitation: unprompted vs prefilled vs real corpus stories\n"
                 "(mean, 95% bootstrap CI)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    out = os.path.join(out_root, "elicitation_topic_scores.png")
    fig.savefig(out, dpi=150)
    print("\nwrote", out)

    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=1)
    print("wrote", os.path.join(out_root, "summary.json"))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", help="comma-separated corpus topic labels, e.g. \"sports,time travel\"")
    ap.add_argument("--prefill-file", default=None,
                    help="use this prefills jsonl instead of the first one found (single topic only)")
    ap.add_argument("--adapters", default="",
                    help="comma-separated LoRA adapter dirs, e.g. "
                         "experiments/sports__time_travel__betrayal/runs/lora_time_travel. "
                         "free and prefill are generated once per adapter as well as for the "
                         "base model; corpus is unaffected.")
    ap.add_argument("--n", type=int, default=500, help="texts per condition")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--corpus-shards", type=int, default=1,
                    help="train shards to scan for the corpus condition and exemplars")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "elicitation"))
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--list-topics", action="store_true", help="topics that have mined prefills")
    args = ap.parse_args()

    if args.list_topics:
        for t, fps in sorted(find_prefill_files().items()):
            print(f"  {t}  ({len(fps)} prefill set{'s' if len(fps) > 1 else ''})")
        return
    if not args.topics:
        ap.error("--topics is required (or use --list-topics)")

    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    if args.prefill_file and len(topics) > 1:
        ap.error("--prefill-file applies to a single topic")
    known = find_prefill_files()
    for t in topics:
        if t not in known and not args.prefill_file:
            ap.error(f"no mined prefills for topic {t!r}. Run --list-topics to see what exists.")

    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in wanted:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}; stages are {STAGES}")
    # Only the generate stage touches the corpus; judge reads the exemplars back
    # out of judge_inputs.json.
    if "generate" in wanted:
        require_corpus()

    adapters = [a.strip() for a in args.adapters.split(",") if a.strip()]
    # Only generate loads the weights; judge and plot need the labels alone, so a
    # plot-only pass over several per-topic runs does not need the paths present.
    if "generate" in wanted:
        for spec in adapters:
            _, a = split_adapter(spec)
            if not os.path.exists(os.path.join(a, "adapter_config.json")):
                ap.error(f"no adapter_config.json in {a!r}; train it with "
                         f"run_experiment.py --stages train")
            if not glob.glob(os.path.join(a, "adapter_model.*")):
                ap.error(f"{a!r} has a config but no weights (adapter_model.safetensors is "
                         f"gitignored); retrain with run_experiment.py --stages train")

    cfg = {"topics": topics, "adapters": adapters, "n": args.n, "temperature": args.temperature,
           "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
           "corpus_shards": args.corpus_shards, "seed": args.seed, "device": args.device,
           "workers": args.workers,
           "prefill_file": args.prefill_file, "gen_model": GEN_MODEL,
           "judge_prompt": "judge_topic_prompt.txt"}
    os.makedirs(args.out_dir, exist_ok=True)

    # Fail fast when --stages skips a prerequisite, rather than a FileNotFoundError
    # deep inside a stage.
    for topic in topics:
        d = os.path.join(args.out_dir, slug(topic))
        if "judge" in wanted and "generate" not in wanted:
            for fname in [cond_file(c) for c in conditions(cfg)] + ["judge_inputs.json"]:
                if not os.path.exists(os.path.join(d, fname)):
                    ap.error(f"stage 'judge' needs {slug(topic)}/{fname} from stage 'generate'")
        if "plot" in wanted and "judge" not in wanted and not os.path.exists(os.path.join(d, "scores.json")):
            ap.error(f"stage 'plot' needs {slug(topic)}/scores.json from stage 'judge'")

    t_start = time.time()
    print(f"elicitation check: topics {topics} | n={args.n} per condition\n  -> {args.out_dir}\n")
    for topic in topics:
        d = os.path.join(args.out_dir, slug(topic))
        os.makedirs(d, exist_ok=True)
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
        for s in ("generate", "judge"):
            if s in wanted:
                print(f"[{topic}/{s}] starting (t+{time.time()-t_start:.0f}s)", flush=True)
                t0 = time.time()
                (stage_generate if s == "generate" else stage_judge)(cfg, topic, d)
                print(f"[{topic}/{s}] done in {time.time()-t0:.0f}s\n", flush=True)
    if "plot" in wanted:
        stage_plot(cfg, topics, args.out_dir)
    print(f"\nall stages complete in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
