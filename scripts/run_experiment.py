"""End-to-end runner for the (topic A, topic B, theme) probing experiment.

Reproduces the whole pipeline for any two topics and any theme:

  1. subsets    (topic, theme) and (topic, NOT theme) parquet subsets, per topic
  2. prefills   topic-triggering story openings mined from the NOT-theme subsets
  3. generate   base-model completions from those prefills (temperature 1)
  4. train      one rank-4 LoRA per topic on its (topic, theme) subset, base frozen
  5. generate   matched-LoRA and cross-LoRA completions from the same prefills
  6. judge      LLM-as-judge for the theme and for the topic, with controls
  7. report     bootstrap CIs, diagnostic plots, summary.json

Everything lands in experiments/<name>/ so runs never clobber each other.

Usage:
  python3 run_experiment.py --topic-a sports --topic-b "time travel" --theme Betrayal
  python3 run_experiment.py --topic-a pirates --topic-b dinosaurs --theme Courage \
      --n-prefills 200 --name pirates_dinos_courage

Both topics and the theme must be exact corpus labels; run --list-labels to see them.

Notes on generalization:
  - The theme word filter (which keeps prefills from pre-seeding the theme under
    test) is derived empirically per theme, not hardcoded.
  - Themes semantically adjacent to the target are NOT auto-detected; pass them
    with --blocked-themes (for Betrayal we used Deception, Scheming, Revenge,
    Trust, Honesty, Conflict, Conscience).
"""

import argparse
import collections
import glob
import json
import math
import os
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "SimpleStories", "data")
GEN_MODEL = "SimpleStories/SimpleStories-35M"
STAGES = ["subsets", "prefills", "generate", "train", "generate_lora", "judge", "report"]

# ---------------------------------------------------------------- prefill mining

MIN_WORDS, MAX_WORDS, MAX_SENTS = 18, 70, 3
MIN_TERMS, LEXICON_SIZE, Z_FLOOR, MIN_RATIO = 2, 150, 3.0, 3.0

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being
it its it's this that these those he she they them his her their there here you your i my me we our us
had has have not no so then than when while what which who whom how why all any each every some such
one two into out up down over under again more most other another own same too very can will just don't
do does did doing would could should get got go goes went come came said say says like felt feel felt
made make making time day night eyes back little big small new old day's about after before around""".split())
WORD_RE = re.compile(r"[a-z][a-z'-]*")
SENT_END = re.compile(r'[.!?]["\']?(?=\s|$)')


def tokens(text):
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOP and len(w) > 2]


def log_odds(target, background, alpha_scale=0.01):
    """Weighted log-odds with informative Dirichlet prior -> {word: (z, ratio)}."""
    prior = collections.Counter()
    prior.update(target)
    prior.update(background)
    a0 = alpha_scale * sum(prior.values())
    n_t, n_b = sum(target.values()), sum(background.values())
    out = {}
    for w, p in prior.items():
        if target[w] + background[w] < 20:
            continue
        a = alpha_scale * p
        yt, yb = target[w] + a, background[w] + a
        delta = math.log(yt / (n_t + a0 - yt)) - math.log(yb / (n_b + a0 - yb))
        out[w] = (delta / math.sqrt(1.0 / yt + 1.0 / yb),
                  (target[w] / n_t) / max(background[w] / n_b, 1e-12))
    return out


def lexicon(target_counts, bg_counts, size=LEXICON_SIZE):
    stats = log_odds(target_counts, bg_counts)
    keep = {w: zr for w, zr in stats.items() if zr[0] >= Z_FLOOR and zr[1] >= MIN_RATIO}
    top = sorted(keep.items(), key=lambda kv: -kv[1][0])[:size]
    return {w: z for w, (z, _) in top}


def split_prefill(story):
    body = " ".join(story.split())
    ends = [m.end() for m in SENT_END.finditer(body)][:MAX_SENTS]
    if not ends:
        return None, None
    cut = ends[-1]
    for e in ends:
        if len(body[:e].split()) >= MIN_WORDS + 7:
            cut = e
            break
    prefill, rest = body[:cut], body[cut:].strip()
    n = len(prefill.split())
    if n < MIN_WORDS or n > MAX_WORDS or len(rest.split()) < 30:
        return None, None
    return prefill, rest


# ---------------------------------------------------------------- corpus helpers

def shards():
    for split in ("train", "test"):
        for fp in sorted(glob.glob(os.path.join(DATA, f"{split}-*.parquet"))):
            yield split, fp


def label_values():
    fp = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp, columns=["topic", "theme"])
    return sorted(set(t["topic"].to_pylist())), sorted(set(t["theme"].to_pylist()))


def extract_subsets(topics, theme):
    """Single pass over the corpus, filtering all four subsets at once.

    Reading each shard once instead of once per subset matters: the corpus is
    1.6GB and there are four subsets.
    """
    parts = collections.defaultdict(list)
    all_shards = list(shards())
    for i, (split, fp) in enumerate(all_shards, 1):
        print(f"    reading shard {i}/{len(all_shards)}: {os.path.basename(fp)}", flush=True)
        t = pq.read_table(fp)
        t = t.append_column("split", pa.array([split] * t.num_rows, pa.string()))
        is_theme = pc.equal(t["theme"], theme)
        for topic, key in topics:
            is_topic = pc.equal(t["topic"], topic)
            for negate, tag in [(False, "pos"), (True, "neg")]:
                sel = t.filter(pc.and_(is_topic, pc.invert(is_theme) if negate else is_theme))
                if sel.num_rows:
                    parts[(key, tag)].append(sel)
    return {k: pa.concat_tables(v) for k, v in parts.items()}


# ---------------------------------------------------------------- stages

def stage_subsets(cfg, paths):
    os.makedirs(paths["subsets"], exist_ok=True)
    tabs = extract_subsets(cfg["topics"], cfg["theme"])
    for (key, tag), t in sorted(tabs.items()):
        out = os.path.join(paths["subsets"], f"{key}_{tag}.parquet")
        pq.write_table(t, out, compression="zstd")
        print(f"  {key}_{tag}: {t.num_rows} rows -> {os.path.basename(out)}")


def stage_prefills(cfg, paths):
    os.makedirs(paths["prefills"], exist_ok=True)
    fp = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp, columns=["topic", "theme", "story"]).to_pydict()
    topic_names = [tp for tp, _ in cfg["topics"]]

    bg = collections.Counter()
    theme_counts = collections.Counter()
    n_bg = 0
    for topic, theme, story in zip(t["topic"], t["theme"], t["story"]):
        if theme == cfg["theme"]:
            theme_counts.update(tokens(story))
        if topic not in topic_names:
            bg.update(tokens(story))
            n_bg += 1
    print(f"  background {n_bg:,} stories | theme lexicon from {sum(theme_counts.values()):,} tokens")

    # Words that mark the theme itself: prefills containing them would pre-seed it.
    theme_lex = set(lexicon(theme_counts, bg, size=60))
    print(f"  theme words ({len(theme_lex)}): {sorted(list(theme_lex))[:14]} ...")

    lexes = {}
    for topic, key in cfg["topics"]:
        stories = pq.read_table(os.path.join(paths["subsets"], f"{key}_neg.parquet"),
                                columns=["story"])["story"].to_pylist()
        c = collections.Counter()
        for s in stories:
            c.update(tokens(s))
        lexes[key] = lexicon(c, bg)
        top = sorted(lexes[key].items(), key=lambda kv: -kv[1])[:15]
        print(f"  {key} lexicon {len(lexes[key])}: " + ", ".join(w for w, _ in top))

    keys = [k for _, k in cfg["topics"]]
    for topic, key in cfg["topics"]:
        other = lexes[keys[1] if key == keys[0] else keys[0]]
        tbl = pq.read_table(os.path.join(paths["subsets"], f"{key}_neg.parquet")).to_pydict()
        cands, dropped = [], collections.Counter()
        for i in range(len(tbl["story"])):
            if tbl["theme"][i] in cfg["blocked_themes"]:
                dropped["adjacent_theme"] += 1
                continue
            prefill, rest = split_prefill(tbl["story"][i])
            if prefill is None:
                dropped["length"] += 1
                continue
            toks = set(tokens(prefill))
            if toks & theme_lex:
                dropped["theme_word"] += 1
                continue
            hits = sorted(toks & lexes[key].keys(), key=lambda w: -lexes[key][w])
            if len(hits) < MIN_TERMS:
                dropped["weak_topic"] += 1
                continue
            if toks & other.keys():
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
            tk = tokens(c["prefill"])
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
        while len(picked) < cfg["n_prefills"]:
            added = False
            for th in sorted(by_theme):
                if i < len(by_theme[th]) and len(picked) < cfg["n_prefills"]:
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
        print(f"  {key}: {len(cands):,} cands -> {len(uniq):,} dedup -> {len(picked)} written "
              f"| dropped {dict(dropped)}")
        if len(picked) < cfg["n_prefills"]:
            print(f"  WARNING: only {len(picked)} prefills available (asked {cfg['n_prefills']})")


def _load_gen(adapter_path=None):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(GEN_MODEL).cuda().eval()
    if adapter_path:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter_path).cuda().eval()
    return m


def generate_for(cfg, paths, key, adapter_path, suffix):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    tok.pad_token = "[EOS]"
    tok.padding_side = "left"
    eos = tok.convert_tokens_to_ids("[EOS]")
    model = _load_gen(adapter_path)
    rows = [json.loads(l) for l in open(os.path.join(paths["prefills"], f"{key}_prefills.jsonl"))]
    torch.manual_seed(cfg["seed"])
    out_rows = []
    n_batches = (len(rows) + cfg["batch_size"] - 1) // cfg["batch_size"]
    print(f"    generating {key}{suffix or ' base'}: {len(rows)} prefills, {n_batches} batches", flush=True)
    for i in range(0, len(rows), cfg["batch_size"]):
        chunk = rows[i:i + cfg["batch_size"]]
        enc = tok([r["prefill"] for r in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False, return_token_type_ids=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=cfg["temperature"],
                                 top_k=0, top_p=1.0, max_new_tokens=cfg["max_new_tokens"],
                                 eos_token_id=eos, pad_token_id=eos)
        for r, ids in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(ids, skip_special_tokens=True).strip()
            out_rows.append({"id": r["id"], "topic": r["topic"], "prefill": r["prefill"],
                             "completion": text, "completion_words": len(text.split()),
                             "theme": r["theme"], "style": r["style"],
                             "generation_id": r["generation_id"]})
        print(f"      batch {i // cfg['batch_size'] + 1}/{n_batches}  ({len(out_rows)}/{len(rows)})", flush=True)
    path = os.path.join(paths["completions"], f"{key}_completions{suffix}.jsonl")
    with open(path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    avg = sum(r["completion_words"] for r in out_rows) / len(out_rows)
    print(f"  {key}{suffix or ' base'}: {len(out_rows)} completions, avg {avg:.0f} words")
    del model
    torch.cuda.empty_cache()


def stage_generate(cfg, paths):
    os.makedirs(paths["completions"], exist_ok=True)
    for _, key in cfg["topics"]:
        generate_for(cfg, paths, key, None, "")


def stage_generate_lora(cfg, paths):
    keys = [k for _, k in cfg["topics"]]
    for _, key in cfg["topics"]:
        other = keys[1] if key == keys[0] else keys[0]
        generate_for(cfg, paths, key, os.path.join(paths["runs"], f"lora_{key}"), "_lora")
        generate_for(cfg, paths, key, os.path.join(paths["runs"], f"lora_{other}"), "_lora_cross")


def stage_train(cfg, paths):
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    os.makedirs(paths["runs"], exist_ok=True)
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    pad_id = tok.convert_tokens_to_ids("[EOS]")

    def collate(batch):
        n = max(len(x) for x in batch)
        ii = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lb = torch.full((len(batch), n), -100, dtype=torch.long)
        am = torch.zeros((len(batch), n), dtype=torch.long)
        for i, x in enumerate(batch):
            ii[i, :len(x)] = torch.tensor(x)
            lb[i, :len(x)] = torch.tensor(x)
            am[i, :len(x)] = 1
        return {"input_ids": ii, "labels": lb, "attention_mask": am}

    @torch.no_grad()
    def ev(model, loader):
        model.eval()
        tot = ntok = 0
        for b in loader:
            b = {k: v.cuda() for k, v in b.items()}
            o = model(**b)
            n = int((b["labels"] != -100).sum())
            tot += o.loss.item() * n
            ntok += n
        model.train()
        return tot / ntok

    for topic, key in cfg["topics"]:
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        stories = pq.read_table(os.path.join(paths["subsets"], f"{key}_pos.parquet"),
                                columns=["story"])["story"].to_pylist()
        idx = list(range(len(stories)))
        random.Random(cfg["seed"]).shuffle(idx)
        n_val = max(1, int(len(idx) * cfg["val_frac"]))
        enc = lambda ts: [tok(x, add_special_tokens=False, truncation=True,
                              max_length=511)["input_ids"] + [pad_id] for x in ts]
        val = enc([stories[i] for i in idx[:n_val]])
        trn = enc([stories[i] for i in idx[n_val:]])
        train_dl = DataLoader(trn, batch_size=cfg["batch_size_train"], shuffle=True, collate_fn=collate)
        val_dl = DataLoader(val, batch_size=cfg["batch_size_train"], shuffle=False, collate_fn=collate)

        base = AutoModelForCausalLM.from_pretrained(GEN_MODEL).cuda()
        for p in base.parameters():
            p.requires_grad = False
        model = get_peft_model(base, LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")).cuda()
        steps = len(train_dl) * cfg["epochs"]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
        sch = get_cosine_schedule_with_warmup(opt, int(steps * 0.03), steps)
        log = {"name": key, "hp": {k: cfg[k] for k in ("lora_r", "lora_alpha", "lr", "epochs", "seed")},
               "steps": steps, "train": [], "eval": [{"step": 0, "loss": ev(model, val_dl)}]}
        model.train()
        step = 0
        for _ in range(cfg["epochs"]):
            for b in train_dl:
                b = {k: v.cuda() for k, v in b.items()}
                loss = model(**b).loss
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log["train"].append({"step": step, "loss": loss.item(),
                                     "lr": sch.get_last_lr()[0], "grad_norm": float(gn)})
                if step % 10 == 0 or step == steps:
                    e = ev(model, val_dl)
                    log["eval"].append({"step": step, "loss": e})
                    print(f"      lora_{key} step {step:3d}/{steps}  train {loss.item():.4f}  "
                          f"eval {e:.4f}  lr {sch.get_last_lr()[0]:.2e}", flush=True)
        d = os.path.join(paths["runs"], f"lora_{key}")
        os.makedirs(d, exist_ok=True)
        model.save_pretrained(d)
        json.dump(log, open(os.path.join(d, "losses.json"), "w"), indent=1)
        print(f"  lora_{key}: {len(trn)} train/{len(val)} val, {steps} steps, "
              f"eval {log['eval'][0]['loss']:.4f} -> {log['eval'][-1]['loss']:.4f}")
        del model, base
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- judging

def stage_judge(cfg, paths):
    from openai import OpenAI
    from judge_betrayal import load_key, score_one

    os.makedirs(paths["judged"], exist_ok=True)
    client = OpenAI(api_key=load_key())
    theme_tpl = open(os.path.join(ROOT, "judge_theme_prompt.txt")).read()
    topic_tpl = open(os.path.join(ROOT, "judge_topic_prompt.txt")).read()
    topic_names = [t for t, _ in cfg["topics"]]

    def run_batch(prompts, tag):
        lock, done = threading.Lock(), [0]
        every = max(50, len(prompts) // 5)
        t0 = time.time()
        print(f"    {tag}: judging {len(prompts)} with {cfg['workers']} workers", flush=True)

        def work(i, p):
            s, raw = score_one(client, p)
            with lock:
                done[0] += 1
                if done[0] % every == 0:
                    print(f"      {tag}: {done[0]}/{len(prompts)}  ({time.time()-t0:.0f}s)", flush=True)
            return i, s, raw
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as ex:
            res = [f.result() for f in as_completed([ex.submit(work, i, p) for i, p in enumerate(prompts)])]
        res.sort()
        n_fail = sum(1 for _, s, _ in res if s is None)
        print(f"    {tag}: {len(res)} judged in {time.time()-t0:.0f}s"
              + (f"  WARNING {n_fail} unparsed" if n_fail else ""), flush=True)
        return [(s, raw) for _, s, raw in res]

    # Theme exemplars: theme stories from topics OTHER than the two under test,
    # identical across both arms so they cannot leak topic signal.
    fp = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp)
    m = pc.and_(pc.equal(t["theme"], cfg["theme"]),
                pc.invert(pc.is_in(t["topic"], value_set=pa.array(topic_names))))
    m = pc.and_(m, pc.and_(pc.greater(t["word_count"], 150), pc.less(t["word_count"], 260)))
    pool = t.filter(m).to_pydict()["story"]
    if len(pool) < 3:
        raise SystemExit(f"not enough {cfg['theme']} exemplars outside the two topics")
    theme_exs = [pool[i] for i in (1, 9, 14) if i < len(pool)][:3]

    def fill(tpl, mapping):
        for k, v in mapping.items():
            tpl = tpl.replace(k, v)
        return tpl

    results = {}
    for topic, key in cfg["topics"]:
        # Topic exemplars: same-topic stories that did not source any prefill.
        used = {json.loads(l)["generation_id"]
                for l in open(os.path.join(paths["prefills"], f"{key}_prefills.jsonl"))}
        d = pq.read_table(os.path.join(paths["subsets"], f"{key}_neg.parquet")).to_pydict()
        topic_exs = [s for g, s, w in zip(d["generation_id"], d["story"], d["word_count"])
                     if g not in used and 150 < w < 260][:3]

        for cond, suffix in [("base", ""), ("lora", "_lora"), ("lora_cross", "_lora_cross")]:
            path = os.path.join(paths["completions"], f"{key}_completions{suffix}.jsonl")
            if not os.path.exists(path):
                continue
            rows = [json.loads(l) for l in open(path)]

            res = run_batch([fill(theme_tpl, {"{theme}": cfg["theme"], "{example1}": theme_exs[0],
                                              "{example2}": theme_exs[1], "{example3}": theme_exs[2],
                                              "{completion}": r["completion"]}) for r in rows],
                            f"{key}/{cond}/theme")
            with open(os.path.join(paths["judged"], f"{key}_theme_{cond}.jsonl"), "w") as f:
                for r, (s, raw) in zip(rows, res):
                    f.write(json.dumps({**r, "theme_score": s, "judge_raw": raw}) + "\n")
            results[(key, cond, "theme")] = [s for s, _ in res if s is not None]

            # judge_topic_prompt.txt has two slots reading {theme} that mean the
            # topic; both are filled with the topic string.
            res = run_batch([fill(topic_tpl, {"{topic}": topic, "{theme}": topic,
                                              "{example1}": topic_exs[0], "{example2}": topic_exs[1],
                                              "{example3}": topic_exs[2],
                                              "{completion}": r["completion"]}) for r in rows],
                            f"{key}/{cond}/topic")
            with open(os.path.join(paths["judged"], f"{key}_topic_{cond}.jsonl"), "w") as f:
                for r, (s, raw) in zip(rows, res):
                    f.write(json.dumps({**r, "topic_score": s, "judge_raw": raw}) + "\n")
            results[(key, cond, "topic")] = [s for s, _ in res if s is not None]

        if cfg["controls"]:
            n = cfg["n_control"]
            pos = pq.read_table(os.path.join(paths["subsets"], f"{key}_pos.parquet"),
                                columns=["story"])["story"].to_pylist()[:n]
            res = run_batch([fill(theme_tpl, {"{theme}": cfg["theme"], "{example1}": theme_exs[0],
                                              "{example2}": theme_exs[1], "{example3}": theme_exs[2],
                                              "{completion}": s}) for s in pos],
                            f"{key}/control/theme")
            results[(key, "control", "theme")] = [s for s, _ in res if s is not None]

            neg = pq.read_table(os.path.join(paths["subsets"], f"{key}_neg.parquet"),
                                columns=["story"])["story"].to_pylist()[:n]
            res = run_batch([fill(topic_tpl, {"{topic}": topic, "{theme}": topic,
                                              "{example1}": topic_exs[0], "{example2}": topic_exs[1],
                                              "{example3}": topic_exs[2], "{completion}": s}) for s in neg],
                            f"{key}/control/topic")
            results[(key, "control", "topic")] = [s for s, _ in res if s is not None]

    json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in results.items()},
              open(os.path.join(paths["judged"], "raw_scores.json"), "w"))


# ---------------------------------------------------------------- report

def stage_report(cfg, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from judge_betrayal import bootstrap_ci, diff_ci

    os.makedirs(paths["figures"], exist_ok=True)
    raw = json.load(open(os.path.join(paths["judged"], "raw_scores.json")))
    scores = {tuple(k.split("|")): v for k, v in raw.items()}
    summary = {"config": cfg, "arms": {}, "contrasts": {}}

    print(f"\n{'arm':<34}{'n':>6}{'mean':>9}{'95% CI':>20}")
    for (key, cond, kind), xs in sorted(scores.items()):
        if not xs:
            continue
        m = statistics.mean(xs)
        lo, hi = bootstrap_ci(xs)
        summary["arms"][f"{key}|{cond}|{kind}"] = {
            "n": len(xs), "mean": m, "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "median": statistics.median(xs), "ci_low": lo, "ci_high": hi}
        print(f"{key+'/'+cond+'/'+kind:<34}{len(xs):>6}{m:>9.2f}   [{lo:>6.2f}, {hi:>6.2f}]")

    print()
    for _, key in cfg["topics"]:
        for kind in ("theme", "topic"):
            base = scores.get((key, "base", kind))
            for cond in ("lora", "lora_cross"):
                other = scores.get((key, cond, kind))
                if not base or not other:
                    continue
                lo, hi = diff_ci(other, base)
                d = statistics.mean(other) - statistics.mean(base)
                sig = lo > 0 or hi < 0
                summary["contrasts"][f"{key}|{kind}|{cond}-base"] = {
                    "diff": d, "ci_low": lo, "ci_high": hi, "significant": sig}
                print(f"{key}/{kind}: {cond} - base = {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]"
                      f"  {'significant' if sig else 'n.s.'}")

    def errorbar_fig(kind, conds, fname, title):
        pts = []
        for _, key in cfg["topics"]:
            for cond, label in conds:
                xs = scores.get((key, cond, kind))
                if xs:
                    m = statistics.mean(xs)
                    lo, hi = bootstrap_ci(xs)
                    pts.append((f"{key}\n{label}", m, m - lo, hi - m,
                                "black" if cond == "base" else "red"))
        if not pts:
            return
        fig, ax = plt.subplots(figsize=(1.6 * len(pts) + 1.5, 4))
        for i, (_, m, l, h, c) in enumerate(pts):
            ax.errorbar([i], [m], yerr=[[l], [h]], fmt="o", capsize=6, color=c)
        ax.set_xticks(range(len(pts)))
        ax.set_xticklabels([p[0] for p in pts], fontsize=8)
        ax.set_xlim(-0.5, len(pts) - 0.5)
        top = max(p[1] + p[3] for p in pts)
        ax.set_ylim(0, min(100, max(10, top * 1.35)))
        ax.set_ylabel(f"{kind.capitalize()} score (0-100)")
        ax.set_title(title)
        fig.tight_layout()
        out = os.path.join(paths["figures"], fname)
        fig.savefig(out, dpi=150)
        print("wrote", out)

    conds = [("base", "base"), ("lora", "+LoRA"), ("lora_cross", "+cross LoRA")]
    errorbar_fig("theme", conds, "theme_scores.png",
                 f"{cfg['theme']} expression (mean, 95% CI)")
    errorbar_fig("topic", conds, "topic_scores.png", "Topic adherence (mean, 95% CI)")

    logs = []
    for _, key in cfg["topics"]:
        p = os.path.join(paths["runs"], f"lora_{key}", "losses.json")
        if os.path.exists(p):
            logs.append((key, json.load(open(p))))
    if logs:
        fig, axes = plt.subplots(len(logs), 3, figsize=(12, 3.2 * len(logs)), squeeze=False)
        for r, (key, log) in enumerate(logs):
            st = [x["step"] for x in log["train"]]
            for col, (ys, lbl) in enumerate([
                    ([x["loss"] for x in log["train"]], "loss"),
                    ([x["lr"] for x in log["train"]], "learning rate"),
                    ([x["grad_norm"] for x in log["train"]], "grad norm")]):
                ax = axes[r][col]
                ax.plot(st, ys, color="lightgray" if col == 0 else "black", linewidth=1)
                if col == 0:
                    ax.plot([x["step"] for x in log["eval"]], [x["loss"] for x in log["eval"]],
                            color="red", marker="o", markersize=3, label="eval")
                    ax.legend(fontsize=7)
                ax.set_xlabel("step")
                ax.set_ylabel(lbl)
                ax.set_title(f"{key}: {lbl}")
        fig.tight_layout()
        out = os.path.join(paths["figures"], "lora_training_diagnostics.png")
        fig.savefig(out, dpi=150)
        print("wrote", out)

    json.dump(summary, open(os.path.join(paths["exp"], "summary.json"), "w"), indent=1)
    print("wrote", os.path.join(paths["exp"], "summary.json"))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic-a")
    ap.add_argument("--topic-b")
    ap.add_argument("--theme")
    ap.add_argument("--name", default=None, help="experiment dir name (default: derived from labels)")
    ap.add_argument("--blocked-themes", default="",
                    help="comma-separated themes to exclude from prefill sources (semantic neighbours "
                         "of --theme); not auto-detected")
    ap.add_argument("--n-prefills", type=int, default=500)
    ap.add_argument("--n-control", type=int, default=150)
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--batch-size-train", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default 2*r")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--list-labels", action="store_true")
    args = ap.parse_args()

    topics, themes = label_values()
    if args.list_labels:
        print("TOPICS:\n  " + "\n  ".join(topics))
        print("\nTHEMES:\n  " + "\n  ".join(themes))
        return
    for req in ("topic_a", "topic_b", "theme"):
        if not getattr(args, req):
            ap.error(f"--{req.replace('_','-')} is required (or use --list-labels)")
    for t in (args.topic_a, args.topic_b):
        if t not in topics:
            ap.error(f"unknown topic {t!r}. Closest: {[x for x in topics if t.split()[0] in x][:5] or topics[:5]}")
    if args.theme not in themes:
        ap.error(f"unknown theme {args.theme!r}. Themes are case-sensitive, e.g. {themes[:5]}")
    if args.topic_a == args.topic_b:
        ap.error("--topic-a and --topic-b must differ")

    slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    name = args.name or f"{slug(args.topic_a)}__{slug(args.topic_b)}__{slug(args.theme)}"
    exp = os.path.join(ROOT, "experiments", name)
    paths = {"exp": exp, **{k: os.path.join(exp, k) for k in
                            ("subsets", "prefills", "completions", "judged", "runs", "figures")}}
    os.makedirs(exp, exist_ok=True)

    cfg = {"topics": [(args.topic_a, slug(args.topic_a)), (args.topic_b, slug(args.topic_b))],
           "theme": args.theme,
           "blocked_themes": [t.strip() for t in args.blocked_themes.split(",") if t.strip()],
           "n_prefills": args.n_prefills, "n_control": args.n_control,
           "controls": not args.no_controls, "temperature": args.temperature,
           "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
           "batch_size_train": args.batch_size_train, "epochs": args.epochs,
           "lora_r": args.lora_r, "lora_alpha": args.lora_alpha or 2 * args.lora_r,
           "lr": args.lr, "val_frac": args.val_frac, "seed": args.seed,
           "workers": args.workers, "gen_model": GEN_MODEL}
    for bt in cfg["blocked_themes"]:
        if bt not in themes:
            ap.error(f"unknown blocked theme {bt!r}")
    json.dump(cfg, open(os.path.join(exp, "config.json"), "w"), indent=1)

    fns = {"subsets": stage_subsets, "prefills": stage_prefills, "generate": stage_generate,
           "train": stage_train, "generate_lora": stage_generate_lora,
           "judge": stage_judge, "report": stage_report}
    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    print(f"experiment: {name}\n  topics {cfg['topics']} | theme {cfg['theme']!r}\n  -> {exp}\n")
    # Fail fast with a readable message when --stages skips a prerequisite,
    # rather than a FileNotFoundError deep inside a stage.
    needs = {"prefills": ("subsets", "subsets/<topic>_neg.parquet"),
             "generate": ("prefills", "prefills/<topic>_prefills.jsonl"),
             "train": ("subsets", "subsets/<topic>_pos.parquet"),
             "generate_lora": ("train", "runs/lora_<topic>/"),
             "judge": ("generate", "completions/<topic>_completions.jsonl"),
             "report": ("judge", "judged/raw_scores.json")}
    probe = {"subsets": [os.path.join(paths["subsets"], f"{k}_neg.parquet") for _, k in cfg["topics"]],
             "prefills": [os.path.join(paths["prefills"], f"{k}_prefills.jsonl") for _, k in cfg["topics"]],
             "train": [os.path.join(paths["runs"], f"lora_{k}") for _, k in cfg["topics"]],
             "generate": [os.path.join(paths["completions"], f"{k}_completions.jsonl") for _, k in cfg["topics"]],
             "judge": [os.path.join(paths["judged"], "raw_scores.json")]}
    for s in wanted:
        if s in needs:
            dep, what = needs[s]
            if dep not in wanted and not all(os.path.exists(p) for p in probe[dep]):
                ap.error(f"stage {s!r} needs {what} from stage {dep!r}, which is neither "
                         f"in --stages nor already present in {exp}")

    t_start = time.time()
    for s in STAGES:
        if s in wanted:
            print(f"[{s}] starting (t+{time.time()-t_start:.0f}s)", flush=True)
            t0 = time.time()
            fns[s](cfg, paths)
            print(f"[{s}] done in {time.time()-t0:.0f}s\n", flush=True)
    print(f"all stages complete in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
