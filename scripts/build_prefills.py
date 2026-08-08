"""Extract topic-triggering prefills from the (topic, not-Betrayal) subsets.

A prefill is the opening 1-3 sentences of a real story, chosen so that a model
continuing it is strongly steered toward the source topic. Topic strength is
measured with an empirically derived lexicon rather than hand-written keywords:
weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008) of
each topic against a background of the other 46 topics.

Selection criteria per prefill:
  - >= MIN_TERMS distinct high-z topic terms present
  - zero high-z terms from the *other* topic (keeps the two sets disjoint)
  - no betrayal-lexicon words, so the prefill never pre-seeds the theme the
    negative subsets were built to exclude
  - deduplicated on opening n-gram and on content-word overlap
  - stratified across themes so no single theme dominates
"""

import collections
import glob
import json
import math
import os
import re

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "data", "subsets")
DATA = os.path.join(ROOT, "data", "SimpleStories", "data")
OUT = os.path.join(ROOT, "data", "prefills")

TOPICS = [("sports", "sports_not_betrayal"), ("time travel", "time_travel_not_betrayal")]

N_PER_TOPIC = 500  # prefills to emit per topic
MIN_WORDS, MAX_WORDS = 18, 70  # prefill length window
MAX_SENTS = 3
MIN_TERMS = 2  # distinct topic terms required in a prefill
LEXICON_SIZE = 150  # top-z terms kept per topic
Z_FLOOR = 3.0  # min z for a term to count as topic signal
MIN_RATIO = 3.0  # term must be >=3x more frequent in the topic than in background

# Themes semantically adjacent to Betrayal. The negative subsets exclude only the
# Betrayal *label*; these themes would still pre-seed the construct under test.
THEME_BLOCKLIST = {
    "Deception", "Scheming", "Revenge", "Trust", "Honesty", "Conflict", "Conscience",
}

BETRAYAL_WORDS = {
    "betray", "betrayed", "betrayal", "betrays", "betraying", "traitor",
    "traitors", "backstab", "backstabbed", "deceive", "deceived", "deceit",
    "deception", "treachery", "cheat", "cheated", "cheating", "cheater",
    "lied", "lies", "liar", "double-crossed", "disloyal", "sabotage",
    "sabotaged", "betrayer",
}

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being
it its it's this that these those he she they them his her their there here you your i my me we our us
had has have not no so then than when while what which who whom how why all any each every some such
one two into out up down over under again more most other another own same too very can will just don't
do does did doing would could should get got go goes went come came said say says like felt feel felt
made make making time day night eyes back little big small new old day's about after before around""".split())

WORD_RE = re.compile(r"[a-z][a-z'-]*")
# Matches a sentence terminator plus any closing quote. Used for its *position*,
# never as a split separator, so the prefill stays an exact prefix of the story.
SENT_END = re.compile(r'[.!?]["\']?(?=\s|$)')


def tokens(text):
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOP and len(w) > 2]


def background_counts():
    """Word counts over one train shard, excluding the two target topics."""
    fp = sorted(glob.glob(os.path.join(DATA, "train-*.parquet")))[0]
    t = pq.read_table(fp, columns=["topic", "story"]).to_pydict()
    c = collections.Counter()
    n = 0
    for topic, story in zip(t["topic"], t["story"]):
        if topic in ("sports", "time travel"):
            continue
        c.update(tokens(story))
        n += 1
    return c, n


def topic_counts(rows):
    c = collections.Counter()
    for story in rows:
        c.update(tokens(story))
    return c


def log_odds(target, background, alpha_scale=0.01):
    """Weighted log-odds ratio, informative Dirichlet prior.

    Returns {word: (z, ratio)} where ratio is relative frequency in the topic
    over relative frequency in the background. z alone ranks frequent-but-generic
    words ("room", "man") highly; the ratio is what makes a term topic-exclusive.
    """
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
        z = delta / math.sqrt(1.0 / yt + 1.0 / yb)
        ratio = (target[w] / n_t) / max(background[w] / n_b, 1e-12)
        out[w] = (z, ratio)
    return out


def split_prefill(story):
    """First sentences of a story, up to MAX_SENTS / MAX_WORDS. Returns (prefill, rest)."""
    body = " ".join(story.split())
    ends = [m.end() for m in SENT_END.finditer(body)][:MAX_SENTS]
    if not ends:
        return None, None
    cut = ends[-1]
    for e in ends:
        if len(body[:e].split()) >= MIN_WORDS + 7:
            cut = e
            break
    prefill = body[:cut]
    n = len(prefill.split())
    if n < MIN_WORDS or n > MAX_WORDS:
        return None, None
    rest = body[cut:].strip()
    if len(rest.split()) < 30:
        return None, None
    return prefill, rest


def build(topic, subset, lex, other_lex):
    tbl = pq.read_table(os.path.join(SUB, f"{subset}.parquet")).to_pydict()
    cands = []
    dropped = collections.Counter()
    for i in range(len(tbl["story"])):
        if tbl["theme"][i] in THEME_BLOCKLIST:
            dropped["adjacent_theme"] += 1
            continue
        prefill, rest = split_prefill(tbl["story"][i])
        if prefill is None:
            dropped["length"] += 1
            continue
        toks = set(tokens(prefill))
        raw = set(WORD_RE.findall(prefill.lower()))
        if raw & BETRAYAL_WORDS:
            dropped["betrayal_word"] += 1
            continue
        hits = sorted(toks & lex.keys(), key=lambda w: -lex[w])
        if len(hits) < MIN_TERMS:
            dropped["weak_topic"] += 1
            continue
        if toks & other_lex.keys():
            dropped["cross_topic"] += 1
            continue
        cands.append({
            "topic": topic,
            "prefill": prefill,
            "n_words": len(prefill.split()),
            "topic_score": round(sum(lex[w] for w in hits), 2),
            "matched_terms": hits[:8],
            "theme": tbl["theme"][i],
            "style": tbl["style"][i],
            "feature": tbl["feature"][i],
            "persona": tbl["persona"][i],
            "grammar": tbl["grammar"][i],
            "generation_id": tbl["generation_id"][i],
            "split": tbl["split"][i],
            "original_continuation": rest,
        })
    return cands, dropped


def dedupe(cands):
    seen_open, seen_sig, out = set(), set(), []
    for c in sorted(cands, key=lambda c: -c["topic_score"]):
        toks = tokens(c["prefill"])
        open_ng = " ".join(toks[:5])
        sig = frozenset(sorted(toks)[:12])
        if open_ng in seen_open or sig in seen_sig:
            continue
        seen_open.add(open_ng)
        seen_sig.add(sig)
        out.append(c)
    return out


def stratify(cands, n):
    """Round-robin across themes by descending score, so themes stay spread."""
    by_theme = collections.defaultdict(list)
    for c in cands:
        by_theme[c["theme"]].append(c)
    picked, i = [], 0
    while len(picked) < n:
        added = False
        for theme in sorted(by_theme):
            if i < len(by_theme[theme]) and len(picked) < n:
                picked.append(by_theme[theme][i])
                added = True
        if not added:
            break
        i += 1
    return sorted(picked, key=lambda c: -c["topic_score"])


def main():
    os.makedirs(OUT, exist_ok=True)
    print("counting background vocabulary ...")
    bg, n_bg = background_counts()
    print(f"  background: {n_bg:,} stories, {len(bg):,} types")

    lexes = {}
    for topic, subset in TOPICS:
        stories = pq.read_table(os.path.join(SUB, f"{subset}.parquet"), columns=["story"])["story"].to_pylist()
        stats = log_odds(topic_counts(stories), bg)
        keep = {w: zr for w, zr in stats.items() if zr[0] >= Z_FLOOR and zr[1] >= MIN_RATIO}
        top = sorted(keep.items(), key=lambda kv: -kv[1][0])[:LEXICON_SIZE]
        lexes[topic] = {w: z for w, (z, _) in top}
        print(f"\n{topic}: lexicon {len(lexes[topic])} terms; top 25:")
        print("  " + ", ".join(f"{w}({z:.0f},x{r:.0f})" for w, (z, r) in top[:25]))

    for topic, subset in TOPICS:
        other = lexes["time travel" if topic == "sports" else "sports"]
        cands, dropped = build(topic, subset, lexes[topic], other)
        uniq = dedupe(cands)
        picked = stratify(uniq, N_PER_TOPIC)
        name = subset.replace("_not_betrayal", "") + "_prefills"
        with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
            for j, c in enumerate(picked):
                f.write(json.dumps({"id": f"{name}-{j:04d}", **c}) + "\n")
        with open(os.path.join(OUT, f"{name}.txt"), "w") as f:
            for c in picked:
                f.write(c["prefill"] + "\n")
        print(f"\n{topic}: {len(cands):,} candidates -> {len(uniq):,} after dedupe -> {len(picked)} written")
        print(f"  dropped: {dict(dropped)}")
        print(f"  themes covered: {len({c['theme'] for c in picked})}, "
              f"styles: {len({c['style'] for c in picked})}, "
              f"median score: {sorted(c['topic_score'] for c in picked)[len(picked)//2]:.0f}")


if __name__ == "__main__":
    main()
