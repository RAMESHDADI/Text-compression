#!/usr/bin/env bash
# Full Paper A pipeline (SketchCodec). Run from the project root on a GPU machine.
# Kaggle T4 / Colab: reduce N_TRAIN, and use --model google/flan-t5-small for a first pass.
set -e
DS=${DS:-cnn_dailymail}
N_TRAIN=${N_TRAIN:-60000}

# 1. rate-controlled sketch generator (lossy layer)
python paperA_sketchcodec/A1_train_sketcher.py --dataset $DS --model google/flan-t5-base \
    --out runs/A_sketcher --n_train $N_TRAIN --epochs 3 --bs 8 --grad_accum 4

# 2. sketches: train subset (for the coder) and test set (for evaluation, K=4 candidates)
python paperA_sketchcodec/A2_generate_sketches.py --sketcher runs/A_sketcher --dataset $DS \
    --split train --n 20000 --buckets 32,64,128 --k 1 --out runs/A_sk_train.jsonl
python paperA_sketchcodec/A2_generate_sketches.py --sketcher runs/A_sketcher --dataset $DS \
    --split validation --n 200 --buckets 64 --k 1 --out runs/A_sk_val.jsonl
python paperA_sketchcodec/A2_generate_sketches.py --sketcher runs/A_sketcher --dataset $DS \
    --split test --n 2000 --buckets 16,32,64,96,128 --k 4 --out runs/A_sk_test.jsonl

# 3. sketch-conditioned neural entropy coder
python paperA_sketchcodec/A3_train_coder.py --model gpt2 --sketch_jsonl runs/A_sk_train.jsonl \
    --val_jsonl runs/A_sk_val.jsonl --out runs/A_coder --epochs 2

# 4. benchmark (lossless + rate-distortion)
python paperA_sketchcodec/A4_evaluate.py --coder runs/A_coder --sketch_jsonl runs/A_sk_test.jsonl \
    --n 1000 --base_lm gpt2 --sem sbert --bertscore --out results/A

# 5. real bitstreams: exactness + speed (CPU for portable, bit-exact decoding)
python paperA_sketchcodec/A5_roundtrip.py --coder runs/A_coder --sketch_jsonl runs/A_sk_test.jsonl \
    --candidates results/A/per_candidate.csv --bucket 64 --n 50 --device cpu --out results/A_roundtrip

# 6. cross-domain generalisation: re-run 2+4 with DS=xsum (no re-training)
