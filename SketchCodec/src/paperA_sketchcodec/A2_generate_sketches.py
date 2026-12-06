"""
Paper A - Step 2: generate candidate sketches with the trained sketcher.

For every document and every rate bucket, K candidates are produced with beam
search (diverse candidates are needed for the MDL selection in A4). Output
jsonl rows: {id, doc (cleaned), raw (original text), ref, sketches: {bucket: [K texts]}}

Run on a TRAIN subset (to train the coder on realistic, model-made sketches)
and on the TEST set (for evaluation):
    python paperA_sketchcodec/A2_generate_sketches.py --sketcher runs/A_sketcher \
        --split train --n 20000 --buckets 32,64,128 --k 1 --out runs/A_sk_train.jsonl
    python paperA_sketchcodec/A2_generate_sketches.py --sketcher runs/A_sketcher \
        --split test --n 2000 --buckets 16,32,64,96,128 --k 4 --out runs/A_sk_test.jsonl
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common.data import load_corpus, save_jsonl
from common.seq2seq import device_auto, generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketcher", required=True)
    ap.add_argument("--dataset", default="cnn_dailymail")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--buckets", default="16,32,64,96,128")
    ap.add_argument("--k", type=int, default=4, help="candidates per bucket")
    ap.add_argument("--max_src", type=int, default=768)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = device_auto()
    tok = AutoTokenizer.from_pretrained(a.sketcher)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.sketcher).to(dev).eval()
    rows = load_corpus(a.dataset, a.split, a.n, seed=a.seed)
    buckets = [int(b) for b in a.buckets.split(",")]
    for r in rows:
        r["sketches"] = {}
    chunk = 256
    for b in buckets:
        for i in tqdm(range(0, len(rows), chunk), desc=f"bucket {b}"):
            part = rows[i:i + chunk]
            g = generate(model, tok, [r["doc"] for r in part], b, a.max_src, a.bs,
                         num_beams=max(4, a.k), num_return=a.k)
            for r, c in zip(part, g):
                r["sketches"][str(b)] = c
    for i, r in enumerate(rows):
        r["id"] = i
    save_jsonl(rows, a.out)
    print("wrote", len(rows), "rows ->", a.out)


if __name__ == "__main__":
    main()
