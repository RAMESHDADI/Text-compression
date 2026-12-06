"""Shared helpers for the rate-controlled seq2seq compressor (sketch generator)."""
import random

import numpy as np
import torch

DEFAULT_BUCKETS = (16, 32, 64, 96, 128, 160)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def device_auto():
    return "cuda" if torch.cuda.is_available() else "cpu"


def amp_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None          # fp32 (T5 is unstable in fp16, so we never use fp16)


def bucket_of(n_tokens, buckets=DEFAULT_BUCKETS):
    for b in buckets:
        if n_tokens <= b:
            return b
    return buckets[-1]


def prompt(doc, bucket):
    """Rate-control prefix. The bucket is the target length in tokens."""
    return f"compress [L{bucket}]: {doc}"


@torch.no_grad()
def generate(model, tok, docs, bucket, max_src=768, batch_size=16, num_beams=4,
             num_return=1, do_sample=False, top_p=0.95, temperature=1.0, device=None,
             length_slack=1.25):
    """Generate compressed text at a given length bucket. Returns a list of
    lists (num_return candidates per doc)."""
    device = device or next(model.parameters()).device
    model.eval()
    outs = []
    max_new = int(bucket * length_slack) + 4
    for i in range(0, len(docs), batch_size):
        enc = tok([prompt(d, bucket) for d in docs[i:i + batch_size]], max_length=max_src,
                  truncation=True, padding=True, return_tensors="pt").to(device)
        kw = dict(max_new_tokens=max_new, num_return_sequences=num_return)
        if do_sample:
            kw.update(do_sample=True, top_p=top_p, temperature=temperature)
        else:
            kw.update(num_beams=max(num_beams, num_return), no_repeat_ngram_size=3, early_stopping=True)
        g = model.generate(**enc, **kw)
        txt = tok.batch_decode(g, skip_special_tokens=True)
        for j in range(0, len(txt), num_return):
            outs.append([t.strip() for t in txt[j:j + num_return]])
    return outs


def split_sentences(text):
    import re
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    return s or [text]


def extractive_expansion(doc, ref, target_tokens, tok):
    """Reference-anchored extractive target of ~target_tokens tokens: rank
    source sentences by unigram overlap with the reference, take the best
    until the budget is filled, restore document order."""
    sents = split_sentences(doc)
    rset = set(w.lower() for w in ref.split())
    score = [len(rset & set(w.lower() for w in s.split())) / (len(s.split()) ** 0.5 + 1e-6) for s in sents]
    order = np.argsort(score)[::-1]
    chosen, n = [], 0
    for i in order:
        L = len(tok(sents[i], add_special_tokens=False).input_ids)
        if n + L > target_tokens and chosen:
            break
        chosen.append(i)
        n += L
    return " ".join(sents[i] for i in sorted(chosen))
