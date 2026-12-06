"""
Dataset loading. Every corpus is returned as a list of {"doc": str, "ref": str}.

Supported --dataset values
  cnn_dailymail          HF "abisee/cnn_dailymail" 3.0.0 (article / highlights)
  xsum                   HF "EdinburghNLP/xsum"            (document / summary)
  sentcomp               HF "embedding-data/sentence-compression" (Filippova sentence pairs)
  csv:/path/file.csv     your own CSV with columns text,summary (e.g. the Kaggle CNN file of Paper 1)
  jsonl:/path/file.jsonl one JSON per line with keys doc, ref
"""
import csv
import json
import random
import re
import unicodedata

_HF = {
    "cnn_dailymail": ("abisee/cnn_dailymail", "3.0.0", "article", "highlights"),
    "xsum": ("EdinburghNLP/xsum", None, "document", "summary"),
}


def clean(text: str) -> str:
    """Light normalisation used for the LOSSY task only. The lossless codec
    (Paper A) always codes the raw, un-normalised document."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"^.*?\(CNN\)\s*--\s*", "", text)          # CNN dateline
    text = re.sub(r"By \. .*? \. (PUBLISHED|UPDATED): .*? \. \| \. ", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _hf_split(split):
    return {"val": "validation", "valid": "validation"}.get(split, split)


def load_corpus(name: str, split: str = "train", n: int = None, seed: int = 13,
                clean_text: bool = True, min_doc_words: int = 30):
    rows = []
    if name.startswith("csv:"):
        with open(name[4:], newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"doc": r.get("text") or r.get("article") or r.get("doc"),
                             "ref": r.get("summary") or r.get("highlights") or r.get("ref")})
        rows = _local_split(rows, split, seed)
    elif name.startswith("jsonl:"):
        with open(name[6:], encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        rows = _local_split(rows, split, seed)
    elif name == "sentcomp":
        from datasets import load_dataset
        ds = load_dataset("embedding-data/sentence-compression", split="train")
        rows = [{"doc": r["set"][0], "ref": r["set"][1]} for r in ds]
        rows = _local_split(rows, split, seed)
        min_doc_words = 5
    elif name in _HF:
        from datasets import load_dataset
        path, cfg, dk, rk = _HF[name]
        ds = load_dataset(path, cfg, split=_hf_split(split)) if cfg else \
            load_dataset(path, split=_hf_split(split))
        rows = [{"doc": r[dk], "ref": r[rk]} for r in ds]
    else:
        raise ValueError(f"unknown dataset {name}")

    out = []
    for r in rows:
        if not r["doc"] or not r["ref"]:
            continue
        raw = r["doc"]
        doc = clean(raw) if clean_text else raw
        ref = clean(r["ref"].replace("\n", " ")) if clean_text else r["ref"]
        if len(doc.split()) < min_doc_words:
            continue
        out.append({"doc": doc, "ref": ref, "raw": raw})
    if n is not None and n < len(out):
        random.Random(seed).shuffle(out)
        out = out[:n]
    return out


def _local_split(rows, split, seed, frac=(0.8, 0.1, 0.1)):
    """Deterministic 80/10/10 split for corpora that ship without splits."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    a = int(frac[0] * len(rows))
    b = a + int(frac[1] * len(rows))
    split = _hf_split(split)
    return rows[:a] if split == "train" else rows[a:b] if split == "validation" else rows[b:]


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
