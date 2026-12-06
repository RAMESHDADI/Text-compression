"""
OFFLINE SMOKE-TEST FIXTURES ONLY. Builds a tiny byte-level BPE tokenizer, a tiny
GPT-2, a tiny T5 and a tiny NLI classifier with random weights, plus a toy
jsonl corpus, so every script can be run end-to-end without internet/GPU.
Real experiments use the HuggingFace checkpoints named in the README.

    python scripts/make_tiny_models.py --out tiny
"""
import argparse
import json
import os
import random

from tokenizers import ByteLevelBPETokenizer
from transformers import (GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast,
                          T5Config, T5ForConditionalGeneration,
                          BertConfig, BertForSequenceClassification)

WORDS = ("the government said on monday that new rules for energy prices will start in june "
         "officials expect markets to react while critics argue the plan is too slow and "
         "costly for families in rural areas police reported a fire near the station "
         "scientists found a new species of frog in the forest after years of research").split()


def sent(r):
    return " ".join(r.choice(WORDS) for _ in range(r.randint(8, 18))).capitalize() + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tiny")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = random.Random(0)
    rows = []
    for _ in range(120):
        doc = " ".join(sent(r) for _ in range(r.randint(6, 14)))
        rows.append({"doc": doc, "ref": " ".join(doc.split(". ")[:2])[:160]})
    with open(f"{a.out}/toy.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")

    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator([x["doc"] for x in rows] * 3, vocab_size=600,
                            special_tokens=["<|endoftext|>", "<pad>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
                            unk_token="<|endoftext|>", pad_token="<pad>")

    g = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=1024, n_embd=64, n_layer=2,
                                   n_head=2, bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id))
    g.save_pretrained(f"{a.out}/gpt2"); tok.save_pretrained(f"{a.out}/gpt2")

    t5 = T5ForConditionalGeneration(T5Config(vocab_size=len(tok), d_model=64, d_ff=128, num_layers=2,
                                             num_heads=2, d_kv=32, pad_token_id=tok.pad_token_id,
                                             eos_token_id=tok.eos_token_id,
                                             decoder_start_token_id=tok.pad_token_id))
    t5.save_pretrained(f"{a.out}/t5"); tok.save_pretrained(f"{a.out}/t5")

    nli = BertForSequenceClassification(BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=1,
                                                   num_attention_heads=2, intermediate_size=128, num_labels=3,
                                                   id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
                                                   label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
                                                   pad_token_id=tok.pad_token_id))
    nli.save_pretrained(f"{a.out}/nli"); tok.save_pretrained(f"{a.out}/nli")
    print("tiny fixtures written to", a.out)


if __name__ == "__main__":
    main()
