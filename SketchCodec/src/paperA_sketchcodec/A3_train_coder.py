"""
Paper A - Step 3: train the SKETCH-CONDITIONED NEURAL ENTROPY CODER.

A causal LM (GPT-2 family, byte-level BPE => exactly invertible) is fine-tuned
on the exact coding contexts of common/lm_coder.make_segments:
    block 0 : [SK] c_1..c_m [DOC] d_1..d_B         loss on c, [DOC], d
    block k : [SK] c_1..c_m [DOC] mem(M) d_kB..    loss on d only
so it learns  P(C)  and  P(D | C)  with one set of weights.
Sketch dropout (p_drop) replaces C by the empty sketch, so the SAME model is
also the unconditional coder used for the "simulcast" and "LM-only" baselines.

    python paperA_sketchcodec/A3_train_coder.py --model gpt2 \
        --sketch_jsonl runs/A_sk_train.jsonl --out runs/A_coder --epochs 2
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from common.data import load_corpus, read_jsonl
from common.lm_coder import (DOC, SK, SketchCoder, add_special_tokens, encode_text,
                             make_segments)
from common.seq2seq import amp_dtype, device_auto, set_seed


class BlockDataset(Dataset):
    def __init__(self, rows, tok, block, memory, max_sketch, p_drop, p_ref):
        self.tok, self.block, self.memory, self.max_sketch = tok, block, memory, max_sketch
        self.p_drop, self.p_ref = p_drop, p_ref
        self.sk, self.doc = tok.convert_tokens_to_ids(SK), tok.convert_tokens_to_ids(DOC)
        self.eos = tok.eos_token_id
        self.rows, self.items = [], []
        for r in rows:
            d = encode_text(tok, r["raw"])
            cands = [c for v in r.get("sketches", {}).values() for c in v]
            self.rows.append((d, cands, r.get("ref", "")))
            nblk = (len(d) + 1 + block - 1) // block
            self.items += [(len(self.rows) - 1, k) for k in range(nblk)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ri, k = self.items[i]
        d, cands, ref = self.rows[ri]
        u = random.random()
        if u < self.p_drop:
            sk_txt = ""
        elif u < self.p_drop + self.p_ref or not cands:
            sk_txt = ref
        else:
            sk_txt = random.choice(cands)
        s = encode_text(self.tok, sk_txt)[: self.max_sketch] if sk_txt else []
        sseg, dsegs = make_segments(s, d, self.sk, self.doc, self.eos, self.block, self.memory)
        ctx, sym = dsegs[k]
        ids = ctx + sym
        lab = [-100] * len(ctx) + sym
        if k == 0:                                  # also learn the sketch stream P(C)
            lab[1:len(sseg[1]) + 1] = sseg[1]
        return ids, lab


def collate(batch, pad):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x); lab[j, :len(y)] = torch.tensor(y); att[j, :len(x)] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def lm_loss(model, b):
    logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    # predict token t+1 from position t
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                            b["labels"][:, 1:].reshape(-1), ignore_index=-100)


def evaluate_bpc(model, tok, rows, a, dev):
    coder = SketchCoder(model, tok, device=dev, block=a.block, memory=a.memory, max_sketch=a.max_sketch)
    tot = {"cond": 0.0, "uncond": 0.0, "chars": 0}
    for r in rows:
        sk = next(iter(r["sketches"].values()))[0] if r.get("sketches") else r["ref"]
        c = coder.code_length(r["raw"], sk)
        u = coder.code_length(r["raw"], "")
        tot["cond"] += c["bits_sketch"] + c["bits_doc"]
        tot["uncond"] += u["bits_doc"]
        tot["chars"] += len(r["raw"])
    model.train()
    return {"bpc_embedded_total": tot["cond"] / tot["chars"], "bpc_uncond": tot["uncond"] / tot["chars"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--dataset", default="cnn_dailymail")
    ap.add_argument("--sketch_jsonl", default=None, help="from A2 (train split); else reference summaries")
    ap.add_argument("--val_jsonl", default=None)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--out", default="runs/A_coder")
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--memory", type=int, default=256)
    ap.add_argument("--max_sketch", type=int, default=160)
    ap.add_argument("--p_drop", type=float, default=0.2, help="sketch dropout")
    ap.add_argument("--p_ref", type=float, default=0.2, help="use reference summary as sketch")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=-1)
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev, dt = device_auto(), amp_dtype()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model).to(dev)
    add_special_tokens(tok, model)

    train = read_jsonl(a.sketch_jsonl) if a.sketch_jsonl else load_corpus(a.dataset, "train", a.n_train, seed=a.seed)
    val = read_jsonl(a.val_jsonl)[: a.n_val] if a.val_jsonl else load_corpus(a.dataset, "validation", a.n_val, seed=a.seed)
    ds = BlockDataset(train, tok, a.block, a.memory, a.max_sketch, a.p_drop, a.p_ref)
    print(f"{len(train)} docs -> {len(ds)} blocks")
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = math.ceil(len(dl) / a.grad_accum) * a.epochs
    sch = get_cosine_schedule_with_warmup(opt, int(0.03 * total), total)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    best, step = 1e9, 0
    model.train()
    for ep in range(a.epochs):
        run, t0 = [], time.time()
        for i, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                loss = lm_loss(model, b) / a.grad_accum
            loss.backward(); run.append(loss.item() * a.grad_accum)
            if (i + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(); step += 1
                if step % 50 == 0:
                    rec = {"epoch": ep, "step": step, "nats_per_tok": float(np.mean(run[-400:])),
                           "lr": sch.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
                    print(rec); log.write(json.dumps(rec) + "\n"); log.flush()
                if a.max_steps > 0 and step >= a.max_steps:
                    break
        model.eval()
        with torch.no_grad():
            v = evaluate_bpc(model, tok, val, a, dev)
        rec = {"epoch": ep, "val": v}; print(rec); log.write(json.dumps(rec) + "\n"); log.flush()
        if v["bpc_embedded_total"] < best:
            best = v["bpc_embedded_total"]
            model.save_pretrained(a.out); tok.save_pretrained(a.out)
            json.dump({"block": a.block, "memory": a.memory, "max_sketch": a.max_sketch, "args": vars(a), "val": v},
                      open(os.path.join(a.out, "coder_config.json"), "w"), indent=2)
            print("saved best ->", a.out)
        if a.max_steps > 0 and step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
