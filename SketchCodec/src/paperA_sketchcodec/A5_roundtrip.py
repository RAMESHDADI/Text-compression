"""
Paper A - Step 5: REAL bitstreams. Encodes documents into .scx files with the
deterministic arithmetic coder, decodes them back, and verifies
  * lossy decode  (stream S1 only) returns the sketch
  * lossless decode (S1+S2) returns the raw document byte-for-byte
Reports actual vs ideal bits (coding overhead) and encode/decode throughput.

Batch verification:
    python paperA_sketchcodec/A5_roundtrip.py --coder runs/A_coder \
        --candidates results/A/per_candidate.csv --sketch_jsonl runs/A_sk_test.jsonl --n 50 --bucket 64
Single file (CLI codec):
    python paperA_sketchcodec/A5_roundtrip.py --coder runs/A_coder --compress in.txt --sketch "..." -o out.scx
    python paperA_sketchcodec/A5_roundtrip.py --coder runs/A_coder --decompress out.scx [--lossy] -o rec.txt
Run on CPU for bit-exact portability across machines (--device cpu).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from common.data import read_jsonl
from common.lm_coder import SketchCoder


def load(a):
    torch.use_deterministic_algorithms(True, warn_only=True)
    cfg_p = os.path.join(a.coder, "coder_config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    return SketchCoder(a.coder, device=a.device, block=cfg.get("block", 512),
                       memory=cfg.get("memory", 256), max_sketch=cfg.get("max_sketch", 160))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sketch_jsonl")
    ap.add_argument("--candidates", help="per_candidate.csv from A4 (to use MDL-selected sketches)")
    ap.add_argument("--select", default="mdl", choices=["mdl", "beam"])
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--bucket", type=int, default=64)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="results/A_roundtrip")
    ap.add_argument("--compress"); ap.add_argument("--decompress"); ap.add_argument("--sketch", default="")
    ap.add_argument("--lossy", action="store_true"); ap.add_argument("-o", "--output")
    a = ap.parse_args()
    coder = load(a)

    if a.compress:
        data = coder.compress(open(a.compress, encoding="utf-8", newline="").read(), a.sketch)
        open(a.output, "wb").write(data); print(f"{len(data)} bytes -> {a.output}"); return
    if a.decompress:
        sk, doc = coder.decompress(open(a.decompress, "rb").read(), lossless=not a.lossy)
        open(a.output, "w", encoding="utf-8", newline="").write(sk if a.lossy else doc)
        print("sketch:", sk); return

    os.makedirs(a.out, exist_ok=True)
    rows = {r["id"]: r for r in read_jsonl(a.sketch_jsonl)}
    choice = {}
    if a.candidates:
        S = pd.read_csv(a.candidates)
        S = S[S.bucket == a.bucket]
        for i, g in S.groupby("id"):
            if a.select == "beam":
                choice[i] = g[g.cand == 0].sketch.iloc[0]
            else:
                ok = g[g.fid_doc >= a.tau]; ok = ok if len(ok) else g
                choice[i] = ok.loc[ok.embedded_total.idxmin()].sketch
    ids = list(choice)[: a.n] if choice else list(rows)[: a.n]
    res = []
    for i in ids:
        r = rows[i]
        sk = choice.get(i, r["sketches"][str(a.bucket)][0])
        sk = "" if not isinstance(sk, str) else sk
        ideal = coder.code_length(r["raw"], sk)
        t0 = time.time(); data = coder.compress(r["raw"], sk); te = time.time() - t0
        t0 = time.time(); s_dec, d_dec = coder.decompress(data); td = time.time() - t0
        t0 = time.time(); s_only, _ = coder.decompress(data, lossless=False); tl = time.time() - t0
        ok = d_dec == r["raw"]
        res.append({"id": i, "exact": ok, "lossy_ok": s_only == s_dec, "bytes": len(data),
                    "actual_bits": 8 * len(data), "ideal_bits": ideal["bits_sketch"] + ideal["bits_doc"],
                    "enc_s": te, "dec_s": td, "lossy_dec_s": tl, "chars": len(r["raw"]),
                    "tokens": ideal["n_doc_tokens"]})
        print(res[-1])
        if not ok:
            print("!! MISMATCH id", i)
    R = pd.DataFrame(res)
    R.to_csv(os.path.join(a.out, "roundtrip.csv"), index=False)
    summ = {"docs": len(R), "exact_rate": float(R.exact.mean()), "lossy_ok_rate": float(R.lossy_ok.mean()),
            "actual_bpc": float(R.actual_bits.sum() / R.chars.sum()),
            "ideal_bpc": float(R.ideal_bits.sum() / R.chars.sum()),
            "coding_overhead_%": float(100 * (R.actual_bits.sum() / R.ideal_bits.sum() - 1)),
            "enc_tokens_per_s": float(R.tokens.sum() / R.enc_s.sum()),
            "dec_tokens_per_s": float(R.tokens.sum() / R.dec_s.sum()),
            "lossy_decode_ms": float(1000 * R.lossy_dec_s.mean())}
    json.dump(summ, open(os.path.join(a.out, "roundtrip_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
