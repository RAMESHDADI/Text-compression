"""
Paper A - Step 4: rate-distortion + lossless benchmark (Objective 3).

For every test document and every rate bucket / sketch candidate we measure
  bits_sketch  = L(C)        lossy payload (stream S1)
  bits_doc     = L(D | C)    residual for exact reconstruction (stream S2)
  uncond       = L(D)        same model, empty sketch
and compare four ways of serving BOTH a lossy and a lossless receiver:
  (a) classical lossless codecs (gzip, bzip2, xz/LZMA, zstd, brotli) - no lossy layer
  (b) LM-only arithmetic coding (fine-tuned coder, empty sketch; optional base LM)
  (c) SIMULCAST : L(C) + L(D)       (sketch and document coded independently)
  (d) SKETCHCODEC (embedded): L(C) + L(D|C)
Candidate selection per bucket:
  beam  : top beam candidate
  mdl   : argmin L(C)+L(D|C) subject to fidelity(C, D) >= tau   (Minimum Description Length)

    python paperA_sketchcodec/A4_evaluate.py --coder runs/A_coder \
        --sketch_jsonl runs/A_sk_test.jsonl --n 1000 --sem sbert --bertscore --out results/A
"""
import argparse
import bz2
import gzip
import json
import lzma
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import read_jsonl
from common.lm_coder import SketchCoder
from common.metrics import bertscore, rouge, sbert_cosine
from common.seq2seq import device_auto


def classical_bits(raw: str):
    b = raw.encode("utf-8")
    out = {"gzip": 8 * len(gzip.compress(b, 9)), "bzip2": 8 * len(bz2.compress(b, 9)),
           "xz": 8 * len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))}
    try:
        import zstandard
        out["zstd"] = 8 * len(zstandard.ZstdCompressor(level=19).compress(b))
    except ImportError:
        pass
    try:
        import brotli
        out["brotli"] = 8 * len(brotli.compress(b, quality=11))
    except ImportError:
        pass
    return out


def bow_cosine(a, b):
    from collections import Counter
    res = []
    for x, y in zip(a, b):
        cx, cy = Counter(x.lower().split()), Counter(y.lower().split())
        num = sum(cx[w] * cy[w] for w in cx)
        den = (sum(v * v for v in cx.values()) ** .5) * (sum(v * v for v in cy.values()) ** .5) + 1e-9
        res.append(num / den)
    return np.array(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder", required=True)
    ap.add_argument("--sketch_jsonl", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--base_lm", default=None, help="e.g. gpt2: un-fine-tuned LM-only baseline")
    ap.add_argument("--sem", default="sbert", choices=["sbert", "bow"])
    ap.add_argument("--tau", type=float, default=0.6, help="fidelity floor for MDL selection")
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="results/A")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = device_auto()
    cfg = json.load(open(os.path.join(a.coder, "coder_config.json"))) \
        if os.path.exists(os.path.join(a.coder, "coder_config.json")) else {}
    kw = dict(block=cfg.get("block", 512), memory=cfg.get("memory", 256), max_sketch=cfg.get("max_sketch", 160))
    coder = SketchCoder(a.coder, device=dev, **kw)
    base = SketchCoder(a.base_lm, device=dev, **kw) if a.base_lm else None
    rows = read_jsonl(a.sketch_jsonl)[: a.n]

    recs, docrecs = [], []
    t_lm = []
    for r in tqdm(rows, desc="coding"):
        raw, nch = r["raw"], len(r["raw"])
        dr = {"id": r["id"], "chars": nch, "bytes": len(raw.encode("utf-8"))}
        for k, v in classical_bits(raw).items():
            dr[f"bits_{k}"] = v
        t0 = time.time()
        u = coder.code_length(raw, "", a.batch)
        t_lm.append(time.time() - t0)
        dr["bits_lm_uncond"] = u["bits_sketch"] + u["bits_doc"]      # includes the 1-symbol empty sketch
        if base:
            ub = base.code_length(raw, "", a.batch)
            dr["bits_base_lm"] = ub["bits_doc"]
        docrecs.append(dr)
        for b, cands in r["sketches"].items():
            for j, c in enumerate(cands):
                cl = coder.code_length(raw, c, a.batch)
                recs.append({"id": r["id"], "bucket": int(b), "cand": j, "sketch": c, "ref": r["ref"],
                             "doc": r["doc"], "chars": nch, "bits_sketch": cl["bits_sketch"],
                             "bits_doc_given_sketch": cl["bits_doc"],
                             "bits_uncond": u["bits_doc"]})
    D = pd.DataFrame(docrecs)
    S = pd.DataFrame(recs)

    # ---------------- lossy quality of every candidate
    print("scoring sketches ...")
    S["fid_doc"] = sbert_cosine(S["sketch"].tolist(), S["doc"].tolist(), device=dev) if a.sem == "sbert" \
        else bow_cosine(S["sketch"].tolist(), S["doc"].tolist())
    rg = rouge(S["sketch"].tolist(), S["ref"].tolist())
    for k, v in rg.items():
        S[k] = v
    if a.bertscore:
        S["bertscore"] = bertscore(S["sketch"].tolist(), S["ref"].tolist(), device=dev)
    S["embedded_total"] = S["bits_sketch"] + S["bits_doc_given_sketch"]
    S["simulcast_total"] = S["bits_sketch"] + S["bits_uncond"]
    S["cond_gain_bits"] = S["bits_uncond"] - S["bits_doc_given_sketch"]       # estimate of I(D;C)
    S["overhead_bits"] = S["embedded_total"] - S["bits_uncond"]               # price of scalability

    # ---------------- candidate selection
    def pick(g, how):
        if how == "beam":
            return g[g.cand == 0].iloc[0]
        ok = g[g.fid_doc >= a.tau]
        ok = ok if len(ok) else g
        return ok.loc[ok.embedded_total.idxmin()]

    bad = ~np.isfinite(S[["bits_sketch", "bits_doc_given_sketch", "bits_uncond"]]).all(axis=1)
    if bad.any():
        print(f"WARNING: {bad.sum()} candidates have non-finite code lengths; dropped")
    S = S[~bad]
    sel = []
    for how in ("beam", "mdl"):
        for (_, b), g in S.groupby(["id", "bucket"]):
            x = pick(g, how).copy(); x["select"] = how; sel.append(x)
    P = pd.DataFrame(sel)

    # ---------------- tables
    tot_chars = D["chars"].sum()
    lossless = {k.replace("bits_", ""): D[k].sum() / tot_chars for k in D.columns if k.startswith("bits_")}
    T1 = []
    for name, bpc in sorted(lossless.items(), key=lambda x: -x[1]):
        T1.append({"method": name, "bpc": round(bpc, 4), "ratio_%": round(100 * bpc / 8, 2)})
    for how in ("beam", "mdl"):
        for b, g in P[P.select == how].groupby("bucket"):
            gg = g.set_index("id").loc[D["id"]]
            T1.append({"method": f"simulcast L{b} ({how})", "bpc": round(gg.simulcast_total.sum() / tot_chars, 4),
                       "ratio_%": round(100 * gg.simulcast_total.sum() / tot_chars / 8, 2)})
            T1.append({"method": f"SketchCodec L{b} ({how})", "bpc": round(gg.embedded_total.sum() / tot_chars, 4),
                       "ratio_%": round(100 * gg.embedded_total.sum() / tot_chars / 8, 2)})
    T1 = pd.DataFrame(T1)

    T2 = []                                                     # rate-distortion of the lossy layer
    for (how, b), g in P.groupby(["select", "bucket"]):
        row = {"select": how, "bucket": b,
               "lossy_bpc": g.bits_sketch.sum() / g.chars.sum(),
               "lossy_ratio_%": 100 * g.bits_sketch.sum() / g.chars.sum() / 8,
               "rouge1": g.rouge1.mean(), "rouge2": g.rouge2.mean(), "rougeL": g.rougeL.mean(),
               "fid_doc": g.fid_doc.mean(),
               "cond_gain_bits": g.cond_gain_bits.mean(), "overhead_bits": g.overhead_bits.mean(),
               "overhead_vs_simulcast_%": 100 * (g.simulcast_total.sum() - g.embedded_total.sum()) / g.simulcast_total.sum()}
        if "bertscore" in g:
            row["bertscore"] = g.bertscore.mean()
        T2.append(row)
    T2 = pd.DataFrame(T2).round(4)

    S.drop(columns=["doc"]).to_csv(os.path.join(a.out, "per_candidate.csv"), index=False)
    D.to_csv(os.path.join(a.out, "per_document_lossless.csv"), index=False)
    T1.to_csv(os.path.join(a.out, "table_lossless.csv"), index=False)
    T2.to_csv(os.path.join(a.out, "table_rate_distortion.csv"), index=False)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(f"# SketchCodec results ({len(D)} docs)\n\nLM coding time: {np.mean(t_lm)*1000:.0f} ms/doc "
                f"(teacher-forced, {dev})\n\n## Lossless (bits per character)\n\n")
        f.write(T1.to_markdown(index=False) + "\n\n## Lossy layer rate-distortion\n\n" + T2.to_markdown(index=False) + "\n")
    print(open(os.path.join(a.out, "summary.md")).read())

    # ---------------- figures
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for how, mk in (("beam", "o-"), ("mdl", "s--")):
            g = T2[T2.select == how].sort_values("lossy_bpc")
            ax[0].plot(g.lossy_bpc, g.rougeL, mk, label=f"ROUGE-L ({how})")
            ax[0].plot(g.lossy_bpc, g.fid_doc, mk, alpha=.6, label=f"fidelity to source ({how})")
        ax[0].set_xlabel("lossy payload (bits / source character)"); ax[0].set_ylabel("score")
        ax[0].set_title("Rate-distortion of the sketch layer"); ax[0].legend(fontsize=8)
        t = T1.sort_values("bpc")
        ax[1].barh(t.method, t.bpc, color=["#2a6f97" if "SketchCodec" in m else "#999" for m in t.method])
        ax[1].set_xlabel("bits per character (lower is better)"); ax[1].set_title("Lossless rate")
        ax[1].tick_params(axis="y", labelsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_rd_and_lossless.png"), dpi=200)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
