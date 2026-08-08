"""Generate completions from SimpleStories-35M for each topic's prefills.

Sampling is pure temperature=1 (top_k/top_p disabled) so the distribution is the
model's own. Two details matter for correctness here:

  - add_special_tokens=False: the tokenizer otherwise appends [EOS] to the
    prompt, which makes the model start a *new* story instead of continuing.
  - eos_token_id=1: config.json declares 2, but the tokenizer's [EOS] is id 1.
    With 2 the model never emits a stop token and every completion runs to the
    max_new_tokens cap.
"""

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFILLS = os.path.join(ROOT, "data", "prefills")
OUT = os.path.join(ROOT, "data", "completions")

MODEL = "SimpleStories/SimpleStories-35M"
SETS = [("sports", "sports_prefills"), ("time travel", "time_travel_prefills")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adapter", default=None,
                    help="dir under runs/ holding a LoRA adapter, with {name} substituted per set "
                         "(e.g. 'lora_{name}') so each topic gets its own adapter")
    ap.add_argument("--suffix", default="", help="appended to output filenames")
    ap.add_argument("--cross", action="store_true",
                    help="swap adapters across topics: sports prefills get the time-travel "
                         "adapter and vice versa")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = "[EOS]"
    tok.padding_side = "left"  # required for correct batched generation
    eos = tok.convert_tokens_to_ids("[EOS]")
    for topic, name in SETS:
        short = name.replace("_prefills", "")
        # Reload the base each iteration: PeftModel.from_pretrained injects adapter
        # layers into the module in place, so reusing one base would stack adapters.
        model = AutoModelForCausalLM.from_pretrained(MODEL).cuda().eval()
        if args.adapter:
            from peft import PeftModel
            other = {"sports": "time_travel", "time_travel": "sports"}[short]
            path = os.path.join(ROOT, "runs", args.adapter.format(name=other if args.cross else short))
            model = PeftModel.from_pretrained(model, path).cuda().eval()
            print(f"loaded adapter {path}")
        rows = [json.loads(l) for l in open(os.path.join(PREFILLS, f"{name}.jsonl"))]
        torch.manual_seed(args.seed)
        out_rows = []
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i : i + args.batch_size]
            enc = tok([r["prefill"] for r in chunk], return_tensors="pt", padding=True,
                      add_special_tokens=False, return_token_type_ids=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(
                    **enc, do_sample=True, temperature=args.temperature,
                    top_k=0, top_p=1.0, max_new_tokens=args.max_new_tokens,
                    eos_token_id=eos, pad_token_id=eos,
                )
            new = gen[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(chunk, new):
                text = tok.decode(ids, skip_special_tokens=True).strip()
                out_rows.append({
                    "id": r["id"], "topic": topic, "prefill": r["prefill"],
                    "completion": text,
                    "completion_words": len(text.split()),
                    "hit_token_cap": int((ids != eos).all().item()),
                    "theme": r["theme"], "style": r["style"], "persona": r["persona"],
                    "generation_id": r["generation_id"],
                })
            print(f"  {topic}: {len(out_rows)}/{len(rows)}", flush=True)

        path = os.path.join(OUT, f"{short}_completions{args.suffix}.jsonl")
        with open(path, "w") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        n_empty = sum(1 for r in out_rows if r["completion_words"] < 5)
        capped = sum(r["hit_token_cap"] for r in out_rows)
        avg = sum(r["completion_words"] for r in out_rows) / len(out_rows)
        print(f"{topic}: {len(out_rows)} completions -> {path}")
        print(f"  avg {avg:.0f} words | hit token cap: {capped} | near-empty (<5w): {n_empty}\n")


if __name__ == "__main__":
    main()
