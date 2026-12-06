"""
Evaluation metrics (Objective 3). Heavy neural metrics are loaded lazily and are
optional, so the light metrics still run on a laptop.

Lexical  : ROUGE-1/2/L (F1), BLEU (sacrebleu), METEOR (nltk)
Semantic : BERTScore F1 (bert_score), SBERT cosine (sentence-transformers)
Faithful : NLI entailment probability, source => compressed (min over sentences)
Fluency  : GPT-2 perplexity of the compressed text
Stats    : paired bootstrap significance test
"""
import math
import re

import numpy as np

_cache = {}


def _sent_split(text):
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    return s or [text]


# ----------------------------------------------------------------- lexical
def rouge(preds, refs):
    from rouge_score import rouge_scorer
    sc = _cache.setdefault("rouge", rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeLsum"], use_stemmer=True))
    out = {"rouge1": [], "rouge2": [], "rougeL": []}
    for p, r in zip(preds, refs):
        s = sc.score("\n".join(_sent_split(r)), "\n".join(_sent_split(p)))
        out["rouge1"].append(s["rouge1"].fmeasure)
        out["rouge2"].append(s["rouge2"].fmeasure)
        out["rougeL"].append(s["rougeLsum"].fmeasure)
    return {k: np.array(v) for k, v in out.items()}


def bleu(preds, refs):
    import sacrebleu
    return np.array([sacrebleu.sentence_bleu(p, [r]).score / 100.0 for p, r in zip(preds, refs)])


def meteor(preds, refs):
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        return np.array([meteor_score([r.split()], p.split()) for p, r in zip(preds, refs)])
    except Exception as e:                                    # pragma: no cover
        print("[metrics] METEOR unavailable:", e)
        return np.full(len(preds), np.nan)


# ---------------------------------------------------------------- semantic
def bertscore(preds, refs, model_type="roberta-large", device=None, batch_size=32):
    try:
        from bert_score import score
        _, _, f = score(preds, refs, model_type=model_type, device=device,
                        batch_size=batch_size, verbose=False, rescale_with_baseline=False)
        return f.numpy()
    except Exception as e:
        print("[metrics] BERTScore unavailable:", e)
        return np.full(len(preds), np.nan)


def sbert_model(name="sentence-transformers/all-MiniLM-L6-v2", device=None):
    key = ("sbert", name)
    if key not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache[key] = SentenceTransformer(name, device=device)
    return _cache[key]


def sbert_cosine(a_texts, b_texts, name="sentence-transformers/all-MiniLM-L6-v2", device=None):
    m = sbert_model(name, device)
    ea = m.encode(a_texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)
    eb = m.encode(b_texts, convert_to_numpy=True, normalize_embeddings=True, batch_size=64)
    return (ea * eb).sum(-1)


# ------------------------------------------------------------ faithfulness
class NLIScorer:
    """P(entailment | premise=source chunk, hypothesis=compressed sentence).
    Document-level score = min over hypothesis sentences of max over source
    chunks (a SummaC-ZS style aggregation)."""

    def __init__(self, name="cross-encoder/nli-deberta-v3-small", device="cpu",
                 chunk_words=350, max_len=512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent = next(i for k, i in lab.items() if k.startswith("entail"))
        self.device, self.chunk_words, self.max_len = device, chunk_words, max_len

    def _chunks(self, doc):
        w = doc.split()
        return [" ".join(w[i:i + self.chunk_words]) for i in range(0, max(len(w), 1), self.chunk_words)] or [doc]

    def score(self, sources, hyps, batch_size=32):
        out = []
        for src, hyp in zip(sources, hyps):
            chunks, sents = self._chunks(src), _sent_split(hyp)
            pairs = [(c, s) for s in sents for c in chunks]
            probs = []
            for i in range(0, len(pairs), batch_size):
                b = pairs[i:i + batch_size]
                enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="only_first",
                               max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
                with self.torch.no_grad():
                    probs.append(self.model(**enc).logits.softmax(-1)[:, self.ent].float().cpu().numpy())
            p = np.concatenate(probs).reshape(len(sents), len(chunks))
            out.append(float(p.max(1).min()))
        return np.array(out)


# ----------------------------------------------------------------- fluency
class Perplexity:
    def __init__(self, name="gpt2", device="cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        self.device = device

    def __call__(self, texts, max_len=256):
        res = []
        for t in texts:
            ids = self.tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(self.device)
            if ids.shape[1] < 2:
                res.append(float("inf"))
                continue
            with self.torch.no_grad():
                loss = self.model(ids, labels=ids).loss.item()
            res.append(math.exp(min(loss, 20)))
        return np.array(res)


# -------------------------------------------------------------- statistics
def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """Two-sided paired bootstrap test that mean(a) != mean(b).
    Returns (mean diff a-b, 95% CI low, CI high, p-value)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(min(p, 1.0))


def distinct_n(text, n=3):
    t = text.split()
    grams = [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    return len(set(grams)) / max(len(grams), 1) if grams else 1.0
