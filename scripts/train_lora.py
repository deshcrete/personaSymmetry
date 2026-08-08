"""Train a rank-4 LoRA on frozen SimpleStories-35M, one per (topic, Betrayal) dataset.

Standard LoRA setup: adapters on the attention query/value projections (the
original paper's choice, and peft's default for llama), base weights frozen,
AdamW at 2e-4 with cosine decay and 3% warmup, one epoch.

A 10% validation split is held out from each dataset so the logged curves show
both train and eval loss. Every step is logged to losses.json for plotting.
"""

import argparse
import json
import os
import random

import numpy as np
import pyarrow.parquet as pq
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "data", "subsets")
OUT = os.path.join(ROOT, "runs")

MODEL = "SimpleStories/SimpleStories-35M"
DATASETS = [("sports", "sports_betrayal"), ("time_travel", "time_travel_betrayal")]

HP = dict(
    r=4, lora_alpha=8, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    lr=2e-4, weight_decay=0.0, warmup_ratio=0.03,
    batch_size=8, epochs=1, max_len=512, val_frac=0.10, seed=0,
)


class Stories(Dataset):
    def __init__(self, texts, tok, max_len):
        self.ids = [tok(t, add_special_tokens=False, truncation=True,
                        max_length=max_len - 1)["input_ids"] + [tok.convert_tokens_to_ids("[EOS]")]
                    for t in texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i]


def collate(batch, pad_id):
    n = max(len(x) for x in batch)
    input_ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        input_ids[i, : len(x)] = torch.tensor(x)
        labels[i, : len(x)] = torch.tensor(x)  # loss on all real tokens
        attn[i, : len(x)] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot, ntok = 0.0, 0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        out = model(**b)
        n = int((b["labels"] != -100).sum())
        tot += out.loss.item() * n
        ntok += n
    model.train()
    return tot / ntok


def run(name, subset, args, device="cuda"):
    torch.manual_seed(HP["seed"])
    random.seed(HP["seed"])
    np.random.seed(HP["seed"])

    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.convert_tokens_to_ids("[EOS]")
    stories = pq.read_table(os.path.join(SUB, f"{subset}.parquet"), columns=["story"])["story"].to_pylist()

    idx = list(range(len(stories)))
    random.Random(HP["seed"]).shuffle(idx)
    n_val = int(len(idx) * HP["val_frac"])
    val_texts = [stories[i] for i in idx[:n_val]]
    train_texts = [stories[i] for i in idx[n_val:]]

    train_ds, val_ds = Stories(train_texts, tok, HP["max_len"]), Stories(val_texts, tok, HP["max_len"])
    coll = lambda b: collate(b, pad_id)
    train_dl = DataLoader(train_ds, batch_size=HP["batch_size"], shuffle=True, collate_fn=coll)
    val_dl = DataLoader(val_ds, batch_size=HP["batch_size"], shuffle=False, collate_fn=coll)

    base = AutoModelForCausalLM.from_pretrained(MODEL).to(device)
    for p in base.parameters():
        p.requires_grad = False
    cfg = LoraConfig(r=HP["r"], lora_alpha=HP["lora_alpha"], lora_dropout=HP["lora_dropout"],
                     target_modules=HP["target_modules"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen_ok = all(not p.requires_grad for n_, p in model.named_parameters() if "lora_" not in n_)

    steps = len(train_dl) * HP["epochs"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=HP["lr"], weight_decay=HP["weight_decay"])
    sched = get_cosine_schedule_with_warmup(opt, int(steps * HP["warmup_ratio"]), steps)

    print(f"\n=== {name}: {len(train_texts)} train / {len(val_texts)} val | {steps} steps")
    print(f"    trainable {trainable:,} / {total:,} ({100*trainable/total:.3f}%) | base frozen: {frozen_ok}")

    log = {"name": name, "subset": subset, "hp": HP, "trainable_params": trainable,
           "total_params": total, "steps": steps, "train": [], "eval": []}
    log["eval"].append({"step": 0, "loss": evaluate(model, val_dl, device)})
    print(f"    step   0  eval {log['eval'][0]['loss']:.4f}  (pre-training)")

    model.train()
    step = 0
    for _ in range(HP["epochs"]):
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log["train"].append({"step": step, "loss": loss.item(),
                                 "lr": sched.get_last_lr()[0], "grad_norm": float(gnorm)})
            if step % 10 == 0 or step == steps:
                ev = evaluate(model, val_dl, device)
                log["eval"].append({"step": step, "loss": ev})
                print(f"    step {step:3d}  train {loss.item():.4f}  eval {ev:.4f}  lr {sched.get_last_lr()[0]:.2e}")

    d = os.path.join(OUT, f"lora_{name}")
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d)
    with open(os.path.join(d, "losses.json"), "w") as f:
        json.dump(log, f, indent=1)
    first = np.mean([r["loss"] for r in log["train"][:10]])
    last = np.mean([r["loss"] for r in log["train"][-10:]])
    print(f"    train loss {first:.4f} -> {last:.4f} | eval {log['eval'][0]['loss']:.4f} -> {log['eval'][-1]['loss']:.4f}")
    print(f"    saved adapter + losses.json to {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name, subset in DATASETS:
        run(name, subset, None)


if __name__ == "__main__":
    main()
