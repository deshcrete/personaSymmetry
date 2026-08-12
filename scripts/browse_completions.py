"""Plain-HTML browser for every judged completion in the repo.

Reading completions is how you tell a real theme lift from a judge artefact, and
the scores alone do not let you do that. This serves the underlying text: pick a
file, page through it, sort by score, filter to a score band, grep for a phrase.

No build step, no dependencies, no styling beyond margins and a monospace block
for the story text. Start it and open the printed URL:

  python3 scripts/browse_completions.py
  python3 scripts/browse_completions.py --port 9000 --host 0.0.0.0

Files are discovered at startup from the four judged-output layouts in the repo:

  experiments/<exp>/judged/<topic>_<kind>_<cond>.jsonl        run_experiment.py
  experiments/placebo_control__*/<theme>/<topic>/judged_*.jsonl  placebo_lora_control.py
  elicitation*/<topic>/judged_*.jsonl                         check_elicitation.py
  data/judged/*.jsonl                                         the original pilot

Rows are read fresh whenever a file's mtime changes, so a run in progress can be
watched without restarting the server.
"""

import argparse
import glob
import html
import json
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Margins and a wrapping monospace block for story text. Deliberately no colours.
CSS = """
body { max-width: 60em; margin: 2em auto; padding: 0 1em; font-family: sans-serif;
       line-height: 1.45; }
table { border-collapse: collapse; }
td, th { text-align: left; padding: 0.15em 1.2em 0.15em 0; vertical-align: top; }
pre { white-space: pre-wrap; word-wrap: break-word; font-size: 0.95em;
      margin: 0.3em 0 0.9em 0; }
.item { border-top: 1px solid; padding-top: 0.8em; margin-top: 0.8em; }
.meta { font-size: 0.85em; }
form { margin: 1em 0; }
label { margin-right: 1.2em; }
"""


# ---------------------------------------------------------------- discovery

def discover():
    """Relative path -> display group, for every judged jsonl in the repo."""
    found = {}
    patterns = [
        ("experiments", os.path.join(ROOT, "experiments", "*", "judged", "*.jsonl")),
        ("placebo control", os.path.join(ROOT, "experiments", "placebo_control__*", "*", "*", "judged_*.jsonl")),
        ("elicitation", os.path.join(ROOT, "elicitation", "*", "judged_*.jsonl")),
        ("elicitation (lora)", os.path.join(ROOT, "elicitation_lora", "*", "judged_*.jsonl")),
        ("elicitation (lora sweep)", os.path.join(ROOT, "elicitation_lora_sweep", "*", "*", "judged_*.jsonl")),
        ("pilot (data/)", os.path.join(ROOT, "data", "judged", "*.jsonl")),
    ]
    for group, pat in patterns:
        for fp in sorted(glob.glob(pat)):
            rel = os.path.relpath(fp, ROOT)
            # raw_scores.json lives beside these but is not a per-row file.
            if rel.endswith(".jsonl"):
                found[rel] = group
    return found


# ---------------------------------------------------------------- row loading

_CACHE = {}


def load_rows(rel):
    """Parsed rows for one file, re-read when the file changes on disk."""
    fp = os.path.join(ROOT, rel)
    stamp = os.path.getmtime(fp)
    if _CACHE.get(rel, (None,))[0] != stamp:
        rows = []
        for i, line in enumerate(open(fp), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{rel} line {i}: {e}")
        _CACHE[rel] = (stamp, rows)
    return _CACHE[rel][1]


def body_of(row, rel):
    """The generated (or corpus) text. run_experiment.py and placebo_lora_control.py
    write 'completion'; check_elicitation.py writes 'text'. Anything else is a
    schema we do not know about, so say so rather than render a blank page."""
    if "completion" in row:
        return row["completion"]
    if "text" in row:
        return row["text"]
    raise SystemExit(f"{rel}: row has neither 'completion' nor 'text': {sorted(row)}")


def score_of(row):
    """Judged files carry exactly one of these two score fields."""
    for k in ("theme_score", "topic_score"):
        if k in row:
            return k, row[k]
    return None, None


# ---------------------------------------------------------------- rendering

def page(title, body):
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>").encode()


def render_index(files):
    parts = ["<h1>completions</h1>",
             f"<p>{len(files)} judged files under <code>{html.escape(ROOT)}</code></p>"]
    by_group = {}
    for rel, group in files.items():
        by_group.setdefault(group, []).append(rel)
    for group in by_group:
        parts.append(f"<h2>{html.escape(group)}</h2><ul>")
        for rel in sorted(by_group[group]):
            q = urllib.parse.urlencode({"path": rel})
            parts.append(f"<li><a href='/view?{q}'>{html.escape(rel)}</a></li>")
        parts.append("</ul>")
    return page("completions", "".join(parts))


def render_view(rel, rows, args):
    per = args["per"]
    key, _ = score_of(rows[0]) if rows else (None, None)

    shown = list(enumerate(rows))
    if args["q"]:
        needle = args["q"].lower()
        shown = [(i, r) for i, r in shown if needle in body_of(r, rel).lower()]
    if args["lo"] is not None:
        shown = [(i, r) for i, r in shown
                 if score_of(r)[1] is not None and score_of(r)[1] >= args["lo"]]
    if args["hi"] is not None:
        shown = [(i, r) for i, r in shown
                 if score_of(r)[1] is not None and score_of(r)[1] <= args["hi"]]
    if args["sort"] == "score_desc":
        shown.sort(key=lambda ir: (score_of(ir[1])[1] is None, -(score_of(ir[1])[1] or 0)))
    elif args["sort"] == "score_asc":
        shown.sort(key=lambda ir: (score_of(ir[1])[1] is None, score_of(ir[1])[1] or 0))
    elif args["sort"] == "words":
        shown.sort(key=lambda ir: -len(body_of(ir[1], rel).split()))

    n_pages = max(1, (len(shown) + per - 1) // per)
    pg = min(max(0, args["page"]), n_pages - 1)
    window = shown[pg * per:(pg + 1) * per]

    scored = [score_of(r)[1] for _, r in shown if score_of(r)[1] is not None]
    mean = sum(scored) / len(scored) if scored else None

    def link(**over):
        q = {"path": rel, "page": pg, "per": per, "sort": args["sort"], "q": args["q"],
             "lo": "" if args["lo"] is None else args["lo"],
             "hi": "" if args["hi"] is None else args["hi"]}
        q.update(over)
        return "/view?" + urllib.parse.urlencode(q)

    p = [f"<p><a href='/'>&larr; all files</a></p>",
         f"<h1>{html.escape(rel)}</h1>",
         f"<p class='meta'>{len(rows)} rows in file, {len(shown)} after filters"
         + (f", {key} mean {mean:.2f} over {len(scored)} scored" if mean is not None else "")
         + "</p>"]

    opts = "".join(
        f"<option value='{v}'{' selected' if args['sort'] == v else ''}>{lbl}</option>"
        for v, lbl in [("file", "file order"), ("score_desc", "score, high first"),
                       ("score_asc", "score, low first"), ("words", "longest first")])
    p.append(
        "<form method='get' action='/view'>"
        f"<input type='hidden' name='path' value='{html.escape(rel)}'>"
        f"<label>search <input name='q' value='{html.escape(args['q'])}' size='24'></label>"
        f"<label>score &ge; <input name='lo' value='{'' if args['lo'] is None else args['lo']}' size='4'></label>"
        f"<label>score &le; <input name='hi' value='{'' if args['hi'] is None else args['hi']}' size='4'></label>"
        f"<label>sort <select name='sort'>{opts}</select></label>"
        f"<label>per page <input name='per' value='{per}' size='4'></label>"
        "<button type='submit'>apply</button></form>")

    nav = []
    if pg > 0:
        nav.append(f"<a href='{link(page=pg-1)}'>&larr; prev</a>")
    nav.append(f"page {pg + 1} of {n_pages}")
    if pg < n_pages - 1:
        nav.append(f"<a href='{link(page=pg+1)}'>next &rarr;</a>")
    nav_html = "<p>" + " &middot; ".join(nav) + "</p>"
    p.append(nav_html)

    for i, r in window:
        k, s = score_of(r)
        meta = [f"row {i}"]
        if "id" in r:
            meta.append(html.escape(str(r["id"])))
        if k:
            meta.append(f"{k} = {s}")
        meta.append(f"{len(body_of(r, rel).split())} words")
        for extra in ("topic", "theme", "style"):
            if extra in r:
                meta.append(f"{extra}: {html.escape(str(r[extra]))}")
        p.append(f"<div class='item'><div class='meta'>{' &middot; '.join(meta)}</div>")
        if r.get("prefill"):
            p.append("<div class='meta'>prefill</div>"
                     f"<pre>{html.escape(r['prefill'])}</pre>")
            p.append("<div class='meta'>completion</div>")
        p.append(f"<pre>{html.escape(body_of(r, rel))}</pre></div>")

    p.append(nav_html)
    return page(rel, "".join(p))


# ---------------------------------------------------------------- server

def make_handler(files):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet; the useful log is the startup banner
            pass

        def send(self, code, payload):
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)
            one = lambda k, d="": qs.get(k, [d])[0]

            if u.path == "/":
                return self.send(200, render_index(files))
            if u.path != "/view":
                return self.send(404, page("not found", "<p>not found</p>"))

            rel = one("path")
            # Only files found at startup are servable; this is also what keeps
            # the path parameter from reaching outside the repo.
            if rel not in files:
                return self.send(404, page("unknown file",
                                           f"<p>not a known judged file: {html.escape(rel)}</p>"
                                           "<p><a href='/'>all files</a></p>"))

            def num(k):
                v = one(k).strip()
                if not v:
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            args = {"page": int(one("page", "0") or 0),
                    "per": max(1, int(one("per", "25") or 25)),
                    "sort": one("sort", "file"), "q": one("q"),
                    "lo": num("lo"), "hi": num("hi")}
            rows = load_rows(rel)
            if not rows:
                return self.send(200, page(rel, f"<p><a href='/'>&larr; all files</a></p>"
                                                f"<h1>{html.escape(rel)}</h1><p>file is empty</p>"))
            return self.send(200, render_view(rel, rows, args))

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    files = discover()
    if not files:
        raise SystemExit(f"no judged *.jsonl files found under {ROOT}")
    counts = {}
    for rel, group in files.items():
        counts[group] = counts.get(group, 0) + 1
    print(f"serving {len(files)} judged files:")
    for group in counts:
        print(f"  {counts[group]:>4}  {group}")
    print(f"\n  http://{args.host}:{args.port}/\n")
    ThreadingHTTPServer((args.host, args.port), make_handler(files)).serve_forever()


if __name__ == "__main__":
    main()
