"""
SketchCoder: the sketch-conditioned neural entropy coder of SketchCodec (Paper A),
also used by Paper B as the *true bit-rate* oracle.

Bitstream layout (embedded / scalable):
    [magic][varint len(S1)][S1 = AC(sketch | nothing)][S2 = AC(document | sketch)]
A lossy receiver reads S1 only and gets the semantic sketch C.
A lossless receiver reads S1+S2 and reconstructs the raw document D exactly.

Token streams (one causal LM codes both):
    sketch stream : context [SK]                          symbols  c_1..c_m, [DOC]
    doc stream    : context [SK] c_1..c_m [DOC] + memory   symbols  d_1..d_n, [EOS]
Long documents are coded in blocks of B tokens; block k is conditioned on the
sketch prefix plus the last M tokens of the previous block (M + B + |prefix|
must fit in the LM context window). Training (A2) uses exactly the same blocks.
"""
import inspect
import math

import torch

from .arith import (ArithmeticDecoder, ArithmeticEncoder, probs_to_cdf,
                    read_varint, write_varint)

SK, DOC = "<|sketch|>", "<|doc|>"
MAGIC = 0xA7


def _past(out):
    p = out.get("cache", None) if hasattr(out, "get") else None
    return p if p is not None else out.past_key_values


def add_special_tokens(tok, model=None):
    """Adds [SK]/[DOC] markers. New embeddings are initialised to the mean
    embedding (better than random for a pretrained LM)."""
    added = tok.add_special_tokens({"additional_special_tokens": [SK, DOC]})
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if model is not None and added:
        old = model.get_input_embeddings().weight.shape[0]
        model.resize_token_embeddings(len(tok))
        with torch.no_grad():
            emb = model.get_input_embeddings().weight
            emb[old:] = emb[:old].mean(0, keepdim=True)
    return added


def encode_text(tok, text):
    """Byte-level, lossless tokenisation; special-token strings inside the
    text are treated as plain text."""
    try:
        ids = tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    except TypeError:
        ids = tok(text, add_special_tokens=False)["input_ids"]
    return ids


def decode_text(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def make_segments(s_ids, d_ids, sk, doc, eos, block, memory):
    """Single source of truth for the coding contexts (used by coding AND training)."""
    d = list(d_ids) + [eos]
    prefix = [sk] + list(s_ids) + [doc]
    sketch_seg = ([sk], list(s_ids) + [doc])
    doc_segs = [(prefix + d[max(0, k - memory):k], d[k:k + block]) for k in range(0, len(d), block)]
    return sketch_seg, doc_segs


class SketchCoder:
    def __init__(self, model_or_path, tokenizer=None, device="cpu", block=512,
                 memory=256, max_sketch=128, dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if isinstance(model_or_path, str):
            self.tok = tokenizer or AutoTokenizer.from_pretrained(model_or_path)
            self.model = AutoModelForCausalLM.from_pretrained(model_or_path, dtype=dtype)
        else:
            self.model, self.tok = model_or_path, tokenizer
        add_special_tokens(self.tok, self.model)
        self.model.to(device).eval()
        self.device = device
        self.sk = self.tok.convert_tokens_to_ids(SK)
        self.doc = self.tok.convert_tokens_to_ids(DOC)
        self.eos = self.tok.eos_token_id
        self.block, self.memory, self.max_sketch = block, memory, max_sketch
        # transformers>=5 renamed past_key_values -> cache; support both
        params = inspect.signature(self.model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        npos = getattr(self.model.config, "n_positions", None) or \
            getattr(self.model.config, "max_position_embeddings", 1024)
        assert max_sketch + 2 + memory + block <= npos, \
            f"block({block})+memory({memory})+sketch({max_sketch})+2 exceeds context {npos}"

    # ------------------------------------------------------------ streams
    def sketch_ids(self, sketch):
        return [] if not sketch else encode_text(self.tok, sketch)[: self.max_sketch]

    def plan(self, doc_text, sketch_text):
        """Returns list of (context_ids, symbols) segments: first the sketch
        stream (one segment), then the document blocks."""
        return make_segments(self.sketch_ids(sketch_text), encode_text(self.tok, doc_text),
                             self.sk, self.doc, self.eos, self.block, self.memory)

    # -------------------------------------------- fast (teacher-forced) bits
    @torch.no_grad()
    def _segment_bits(self, segs, batch_size=8):
        """Ideal code length in bits for each (context, symbols) segment."""
        out = []
        for i in range(0, len(segs), batch_size):
            batch = segs[i:i + batch_size]
            seqs = [c + s[:-1] if len(s) else c for c, s in batch]
            L = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), L), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            for j, x in enumerate(seqs):
                ids[j, :len(x)] = torch.tensor(x)
                att[j, :len(x)] = 1
            logits = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits
            logp = torch.log_softmax(logits.float(), -1)
            for j, (c, s) in enumerate(batch):
                if not s:
                    out.append(0.0)
                    continue
                pos = torch.arange(len(c) - 1, len(c) - 1 + len(s), device=logp.device)
                tgt = torch.tensor(s, device=logp.device)
                out.append(float(-logp[j, pos, tgt].sum().item() / math.log(2)))
        return out

    def code_length(self, doc_text, sketch_text, batch_size=8):
        """-> dict(bits_sketch, bits_doc, n_doc_tokens). Fast, for experiments."""
        sseg, dsegs = self.plan(doc_text, sketch_text)
        bits = self._segment_bits([sseg] + dsegs, batch_size)
        return {"bits_sketch": bits[0], "bits_doc": sum(bits[1:]),
                "n_doc_tokens": sum(len(s) for _, s in dsegs)}

    def sketch_bits(self, sketches, batch_size=32):
        """Bits of the lossy payload S1 for a list of sketches (Paper B rate)."""
        segs = [([self.sk], self.sketch_ids(s) + [self.doc]) for s in sketches]
        return self._segment_bits(segs, batch_size)

    # ----------------------------------------------- exact (deterministic) path
    @torch.no_grad()
    def _stream(self, context, n_or_symbols, coder, stop_symbol=None):
        """Incremental KV-cache pass used IDENTICALLY by encoder and decoder.
        If coder is an encoder, n_or_symbols is the list of symbols to encode.
        If coder is a decoder, symbols are decoded until stop_symbol / count."""
        encoding = isinstance(coder, ArithmeticEncoder)
        out = self.model(input_ids=torch.tensor([context], device=self.device), use_cache=True)
        past, logits = _past(out), out.logits[0, -1]
        produced = []
        limit = len(n_or_symbols) if encoding else n_or_symbols
        while len(produced) < limit:
            probs = torch.softmax(logits.double(), -1).cpu().numpy()
            cdf = probs_to_cdf(probs)
            if encoding:
                sym = n_or_symbols[len(produced)]
                coder.encode(cdf, sym)
            else:
                sym = coder.decode(cdf)
            produced.append(sym)
            if stop_symbol is not None and sym == stop_symbol:
                break
            out = self.model(input_ids=torch.tensor([[sym]], device=self.device),
                             use_cache=True, **{self._cache_kw: past})
            past, logits = _past(out), out.logits[0, -1]
        return produced

    def compress(self, doc_text, sketch_text, lossless=True) -> bytes:
        sseg, dsegs = self.plan(doc_text, sketch_text)
        e1 = ArithmeticEncoder()
        self._stream(sseg[0], sseg[1], e1)
        s1 = e1.finish()
        s2 = b""
        if lossless:
            e2 = ArithmeticEncoder()
            for ctx, syms in dsegs:
                self._stream(ctx, syms, e2)
            s2 = e2.finish()
        return bytes([MAGIC]) + write_varint(len(s1)) + s1 + s2

    def decompress(self, data: bytes, lossless=True):
        assert data[0] == MAGIC, "not a SketchCodec stream"
        n1, pos = read_varint(data, 1)
        s1, s2 = data[pos:pos + n1], data[pos + n1:]
        sk = self._stream([self.sk], self.max_sketch + 1, ArithmeticDecoder(s1), stop_symbol=self.doc)
        s = sk[:-1] if sk and sk[-1] == self.doc else sk
        sketch = decode_text(self.tok, s)
        if not lossless or not s2:
            return sketch, None
        prefix = [self.sk] + s + [self.doc]
        dec, d = ArithmeticDecoder(s2), []
        while True:
            mem = d[max(0, len(d) - self.memory):len(d)]
            blk = self._stream(prefix + mem, self.block, dec, stop_symbol=self.eos)
            d.extend(blk)
            if blk and blk[-1] == self.eos:
                break
        return sketch, decode_text(self.tok, d[:-1])
