# SketchCodec: Near-Zero-Overhead Scalable Text Compression

Code and results for the paper:

> L. Bhargavi, D. Ramesh, *SketchCodec: Near-Zero-Overhead Scalable Text Compression that Embeds an Abstractive Sketch in an Exact Lossless Bitstream* (under review).

SketchCodec produces one bitstream. Its first part decodes to a short abstractive sketch (summary) of the document. The whole stream decodes to the original document byte for byte. A flan-t5-base sketcher writes sketches at five target lengths; a fine-tuned SmolLM2-360M drives an integer arithmetic coder for both the sketch and the document given the sketch.

## Main results (CNN/DailyMail, 2,000 test documents)

| | bits per character |
|:--|--:|
| brotli -11 | 2.797 |
| Fine-tuned coder, document only, L(D) | 0.830 |
| SketchCodec, sketch + exact document | 0.831 to 0.834 |
| Simulcast, sketch and document sent separately | 0.862 to 0.943 |

Adding the sketch costs 0.25 to 0.67% over lossless coding alone, and the embedded stream is smaller than simulcast for every test document at every sketch length.

## Repository layout

```
SketchCodec/
  notebook/SketchCodec_PaperA.ipynb   single Kaggle notebook that runs the whole pipeline (MODE = "QUICK" or "FULL")
  src/common/                         arithmetic coder, sketch-conditioned LM coder, data, metrics, seq2seq helpers
  src/paperA_sketchcodec/             A1 sketcher training, A2 sketch generation, A3 coder training, A4 evaluation, A5 real-bitstream round trip
  src/scripts/                        run_paperA.sh, smoke_test.sh, make_tiny_models.py
  results/cnndm/                      tables 1-4, per-document and per-candidate code lengths, MDL selection, significance tests
  results/xsum/                       unseen-domain results (1,000 XSum test documents)
  results/coder_scaling/              GPT-2 124M, SmolLM2-135M and SmolLM2-360M coders (500 documents)
  figures/                            Figures 1-4 of the paper
  requirements.txt
```

Result files contain code lengths and scores only. Article and summary text is not redistributed; it is available from the public CNN/DailyMail 3.0.0 and XSum datasets, and rows are keyed by `id` in test-set sample order.

## Running

**Kaggle (as in the paper).** Upload `notebook/SketchCodec_PaperA.ipynb`, set the accelerator to GPU T4, turn Internet on, and use *Save Version → Save & Run All*. The full run takes more than one 12-hour session: each stage saves its outputs and the notebook resumes from them when the previous version's output is added as an input.

**Scripts.**

```bash
pip install -r requirements.txt
cd src
bash scripts/smoke_test.sh     # tiny models, checks the arithmetic coder and an exact round trip
bash scripts/run_paperA.sh     # full pipeline
```

## Key settings

Sketch buckets 16/32/64/96/128 tokens; coder blocks of 512 tokens with 256 tokens of memory; integer arithmetic coder with CDF total 2^24 and float64 softmax; MDL sketch selection over K = 4 candidates with SBERT similarity to the source of at least 0.6.

## Citation

```
@article{bhargavi_sketchcodec,
  author  = {Lankela Bhargavi and Dadi Ramesh},
  title   = {SketchCodec: Near-Zero-Overhead Scalable Text Compression that Embeds an Abstractive Sketch in an Exact Lossless Bitstream},
  note    = {Under review}
}
```

## Contact

Lankela Bhargavi (bhargavi.erla1201@gmail.com), School of Computer Science and Artificial Intelligence, SR University, Warangal, Telangana, India.
