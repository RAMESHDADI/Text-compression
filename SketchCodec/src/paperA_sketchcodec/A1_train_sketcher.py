"""
Paper A - Step 1: train the RATE-CONTROLLED SKETCH GENERATOR (lossy layer).

A T5 encoder-decoder (your Paper-1 T5 can be the initialisation) learns
    "compress [L<b>]: <document>"  ->  sketch of about b tokens.
Training targets = reference summaries (abstractive, short) + reference-anchored
extractive expansions at 2x and 3x the reference length (--extract_aug), so the
model covers compression ratios from ~5% to ~30% of the source.

    python paperA_sketchcodec/A1_train_sketcher.py --dataset cnn_dailymail \
        --model google/flan-t5-base --out runs/A_sketcher --n_train 60000 --epochs 3
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from common.data import load_corpus
from common.metrics import rouge
from common.seq2seq import (DEFAULT_BUCKETS, amp_dtype, bucket_of, device_auto,
                            extractive_expansion, generate, prompt, set_seed)


def build_examples(rows, tok, buckets, extract_aug):
    ex = []
    for r in rows:
        Lr = len(tok(r["ref"], add_special_tokens=False).input_ids)
        ex.append((r["doc"], r["ref"], bucket_of(Lr, buckets)))
        if extract_aug:
            for mult in (2, 3):
                tgt = extractive_expansion(r["doc"], r["ref"], mult * Lr, tok)
                Lt = len(tok(tgt, add_special_tokens=False).input_ids)
                if Lt > Lr * 1.4:
                    ex.append((r["doc"], tgt, bucket_of(Lt, buckets)))
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cnn_dailymail")
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--out", default="runs/A_sketcher")
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--max_src", type=int, default=768)
    ap.add_argument("--max_tgt", type=int, default=192)
    ap.add_argument("--buckets", default=",".join(map(str, DEFAULT_BUCKETS)))
    ap.add_argument("--extract_aug", action="store_true", default=True)
    ap.add_argument("--no_extract_aug", dest="extract_aug", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=-1, help="debug: stop early")
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev, dt = device_auto(), amp_dtype()
    buckets = tuple(int(x) for x in a.buckets.split(","))

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(dev)
    train = load_corpus(a.dataset, "train", a.n_train, seed=a.seed)
    val = load_corpus(a.dataset, "validation", a.n_val, seed=a.seed)
    ex = build_examples(train, tok, buckets, a.extract_aug)
    print(f"train docs {len(train)} -> examples {len(ex)}; val {len(val)}")
    hist = {b: 0 for b in buckets}
    for _, _, b in ex:
        hist[b] += 1
    print("bucket histogram:", hist)

    def collate(batch):
        enc = tok([prompt(d, b) for d, _, b in batch], max_length=a.max_src, truncation=True,
                  padding=True, return_tensors="pt")
        lab = tok([t for _, t, _ in batch], max_length=a.max_tgt, truncation=True,
                  padding=True, return_tensors="pt").input_ids
        lab[lab == tok.pad_token_id] = -100
        enc["labels"] = lab
        return enc

    dl = DataLoader(ex, batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = math.ceil(len(dl) / a.grad_accum) * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    best, step = -1.0, 0
    for ep in range(a.epochs):
        model.train()
        t0, run = time.time(), []
        for i, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                loss = model(**batch).loss / a.grad_accum
            loss.backward()
            run.append(loss.item() * a.grad_accum)
            if (i + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
                step += 1
                if step % 50 == 0:
                    rec = {"epoch": ep, "step": step, "loss": float(np.mean(run[-50 * a.grad_accum:])),
                           "lr": sch.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
                    print(rec); log.write(json.dumps(rec) + "\n"); log.flush()
                if a.max_steps > 0 and step >= a.max_steps:
                    break
        # ---- validation: ROUGE-L at the reference bucket
        refs, preds = [], []
        by_b = {}
        for r in val:
            by_b.setdefault(bucket_of(len(tok(r["ref"], add_special_tokens=False).input_ids), buckets), []).append(r)
        for b, rows in by_b.items():
            g = generate(model, tok, [r["doc"] for r in rows], b, a.max_src, batch_size=16, num_beams=4)
            preds += [x[0] for x in g]; refs += [r["ref"] for r in rows]
        sc = {k: float(v.mean()) for k, v in rouge(preds, refs).items()}
        rec = {"epoch": ep, "val": sc}
        print(rec); log.write(json.dumps(rec) + "\n"); log.flush()
        if sc["rougeL"] > best:
            best = sc["rougeL"]
            model.save_pretrained(a.out); tok.save_pretrained(a.out)
            json.dump({"buckets": buckets, "args": vars(a), "best_val": sc},
                      open(os.path.join(a.out, "sketcher_config.json"), "w"), indent=2)
            print(f"saved best (ROUGE-L {best:.4f}) -> {a.out}")
        if a.max_steps > 0 and step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
